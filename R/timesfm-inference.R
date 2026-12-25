# Portions derived from TimesFM, Copyright 2025 Google LLC.
# Translated and modified for R by the zutsfm authors.
# Licensed under Apache-2.0; see inst/COPYRIGHTS and
# inst/LICENSES/Apache-2.0.txt.

# TimesFM preprocessing and forecast transforms, on R doubles (zulm D39).
# The network and its decode loop are in R/timesfm-zulm.R.

timesfm_round_up <- function(value, multiple) {
  as.integer(ceiling(value / multiple) * multiple)
}

# Output channels of the pinned checkpoint: channel 1 carries the point
# forecast and channels 2..(q+1) the trained quantiles in ascending order.
# Every index the decode and forecast-flag transforms use is derived here, so a
# checkpoint with a different quantile set cannot silently read a wrong channel.
timesfm_channel_layout <- function(config) {
  quantiles <- as.numeric(config$quantiles)
  quantile_channels <- seq_along(quantiles) + 1L
  median_channel <- which.min(abs(quantiles - 0.5)) + 1L
  list(
    outputs           = length(quantiles) + 1L,
    quantile_channels = quantile_channels,
    median_channel    = median_channel,
    lower_channels    = quantile_channels[quantile_channels < median_channel],
    upper_channels    = quantile_channels[quantile_channels > median_channel]
  )
}

# The checkpoint's position budget covers the context *and* the rounded forecast
# block, so usable history shrinks as the horizon grows. Deriving it per series
# keeps a forecast independent of whichever other series share its batch.
timesfm_usable_context <- function(horizon, config) {
  limit <- as.integer(config$context_length)
  point_horizon <- as.integer(config$horizon_length)
  limit - timesfm_round_up(horizon, point_horizon)
}

# `update_running_stats` of the reference, patch by patch. Rows are series;
# `start` continues the statistics where an earlier call left them.
timesfm_running_stats <- function(values, observed, patch, start = NULL) {
  b <- nrow(values)
  k <- ncol(values) %/% patch
  n <- start$n %||% numeric(b)
  mu <- start$mu %||% numeric(b)
  sigma <- start$sigma %||% numeric(b)
  patch_mu <- matrix(0, b, k)
  patch_sigma <- matrix(0, b, k)
  for (j in seq_len(k)) {
    cols <- (j - 1L) * patch + seq_len(patch)
    x <- values[, cols, drop = FALSE]
    keep <- observed[, cols, drop = FALSE] * 1
    inc_n <- rowSums(keep)
    inc_safe <- ifelse(inc_n == 0, 1, inc_n)
    inc_mu <- ifelse(inc_n == 0, 0, rowSums(x * keep) / inc_safe)
    inc_var <- ifelse(inc_n == 0, 0, rowSums((x - inc_mu)^2 * keep) / inc_safe)
    new_n <- n + inc_n
    new_safe <- ifelse(new_n == 0, 1, new_n)
    new_mu <- ifelse(new_n == 0, 0, (n * mu + inc_mu * inc_n) / new_safe)
    new_var <- (n * sigma^2 + inc_n * inc_var + n * (mu - new_mu)^2 +
                  inc_n * (inc_mu - new_mu)^2) / new_safe
    new_var <- ifelse(new_n == 0, 0, new_var)
    n <- new_n
    mu <- new_mu
    sigma <- sqrt(pmax(new_var, 0))
    patch_mu[, j] <- mu
    patch_sigma[, j] <- sigma
  }
  list(n = n, mu = mu, sigma = sigma, patch_mu = patch_mu, patch_sigma = patch_sigma)
}

# The reference's revin, forward: each value by its patch's statistics, with a
# near-zero spread replaced by 1. Its inverse is `y * sigma + mu`.
timesfm_revin <- function(values, stats, patch) {
  spread <- ifelse(stats$patch_sigma < 1e-6, 1, stats$patch_sigma)
  expand <- function(m) m[, rep(seq_len(ncol(m)), each = patch), drop = FALSE]
  (values - expand(stats$patch_mu)) / expand(spread)
}

# The reference's forecast flags on one series: the flip-invariance average
# of the forward and sign-flipped decodes, the continuous quantile head's
# spreads around the decoded median, the crossing repair, and the positivity
# clamp when every observed value is non-negative. `forward` and `flipped`
# hold `point`, the decoded blocks, and `quantiles`, the quantile head, as
# matrices of time steps by output channels.
timesfm_forecast_flags <- function(forward, flipped, horizon, positive, layout) {
  flip <- function(m) m[, c(1L, rev(layout$quantile_channels)), drop = FALSE]
  steps <- seq_len(horizon)
  full <- (forward$point[steps, , drop = FALSE] - flip(flipped$point[steps, , drop = FALSE])) / 2
  spreads <- (forward$quantiles - flip(flipped$quantiles)) / 2
  median <- layout$median_channel
  for (channel in c(layout$lower_channels, layout$upper_channels)) {
    full[, channel] <- spreads[steps, channel] - spreads[steps, median] + full[, median]
  }
  for (channel in rev(layout$lower_channels)) {
    full[, channel] <- pmin(full[, channel], full[, channel + 1L])
  }
  for (channel in layout$upper_channels) {
    full[, channel] <- pmax(full[, channel], full[, channel - 1L])
  }
  if (positive) full <- pmax(full, 0)
  full
}

# Rows are series, left-padded to a whole number of patches; `masks` is TRUE
# on the padding. The reference reads the context in float32.
timesfm_check_horizons <- function(horizons, config) {
  # The continuous quantile head covers 1024 steps, so the reference refuses
  # a longer horizon; the handle does too, not only the engine's pre-flight.
  longest <- as.integer(config$quantile_horizon_length)
  if (any(horizons > longest)) {
    zuk_abort_capability(
      c(
        "Requested horizon exceeds the model's capability.",
        "i" = "This checkpoint supports at most {.val {longest}}."
      ),
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      capability = "horizon",
      requested = horizons[horizons > longest],
      supported = longest
    )
  }
  usable <- vapply(horizons, timesfm_usable_context, integer(1), config = config)
  if (any(usable <= 0L)) {
    zuk_abort_capability(
      "Requested horizon leaves no room for context inside the checkpoint's position budget.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      capability = "horizon",
      requested = horizons[usable <= 0L],
      supported = as.integer(config$context_length) - as.integer(config$horizon_length)
    )
  }
  usable
}

timesfm_prepare_batch <- function(contexts, horizons, config) {
  patch <- as.integer(config$patch_length)
  usable <- timesfm_check_horizons(horizons, config)
  contexts <- lapply(seq_along(contexts), function(i) {
    utils::tail(as.numeric(contexts[[i]]), usable[[i]])
  })
  padded_length <- timesfm_round_up(max(vapply(contexts, length, integer(1))), patch)
  values <- matrix(0, nrow = length(contexts), ncol = padded_length)
  masks <- matrix(TRUE, nrow = length(contexts), ncol = padded_length)
  for (i in seq_along(contexts)) {
    index <- seq.int(padded_length - length(contexts[[i]]) + 1L, padded_length)
    values[i, index] <- contexts[[i]]
    masks[i, index] <- FALSE
  }
  list(inputs = zulm_f32(values), masks = masks)
}

timesfm_predict_batch <- function(runtime, contexts, horizons, quantile_levels, config) {
  if (!length(contexts)) return(list())
  horizons <- as.integer(horizons)
  if (length(horizons) != length(contexts)) {
    zuk_abort_capability(
      "TimesFM needs one horizon per context.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      capability = "horizon",
      requested = length(horizons),
      supported = length(contexts)
    )
  }
  if (any(vapply(contexts, length, integer(1)) == 0L)) {
    zuk_abort_capability(
      "TimesFM requires at least one observed context value.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      capability = "context",
      requested = 0L,
      supported = "at least one finite observation"
    )
  }
  # Resolve output channels before any tensor work, so an unsupported level is a
  # typed refusal rather than an NA column the engine later reports as a bug.
  layout <- timesfm_channel_layout(config)
  trained <- as.numeric(config$quantiles)
  matched <- zuk_match_quantile_levels(quantile_levels, trained)
  if (anyNA(matched)) {
    zuk_abort_quantile_levels(
      c(
        "TimesFM cannot emit every requested quantile level.",
        "x" = "Unsupported: {.val {as.numeric(quantile_levels)[is.na(matched)]}}.",
        "i" = "Trained levels: {.val {trained}}."
      ),
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      requested = as.numeric(quantile_levels),
      supported = trained
    )
  }
  channels <- layout$quantile_channels[matched]

  timesfm_check_horizons(horizons, config)
  # Series decode in groups that need the same number of decode steps. A
  # group's padded context then fits its own position budget, which leaves
  # room in the key-value cache for its decoded blocks; padding a short
  # horizon's long context to share a batch with a long horizon would not.
  steps <- (horizons - 1L) %/% as.integer(config$horizon_length)
  forecasts <- vector("list", length(contexts))
  for (group in split(seq_along(contexts), steps)) {
    forecasts[group] <- timesfm_predict_group(
      runtime, contexts[group], horizons[group], channels, layout, config
    )
  }
  forecasts
}

timesfm_predict_group <- function(runtime, contexts, horizons, channels, layout, config) {
  prepared <- timesfm_prepare_batch(contexts, horizons, config)
  b <- length(contexts)
  horizon <- max(horizons)
  # The forward and the sign-flipped series decode as one batch.
  decoded <- timesfm_zulm_decode(
    runtime, rbind(prepared$inputs, -prepared$inputs),
    rbind(prepared$masks, prepared$masks), horizon, config
  )
  # The padding is zeros, so it counts as non-negative, as in the reference.
  positive <- apply(prepared$inputs >= 0, 1L, all)
  lapply(seq_len(b), function(i) {
    one <- function(k) list(point = decoded$point[[k]], quantiles = decoded$quantiles[[k]])
    full <- timesfm_forecast_flags(one(i), one(b + i), horizon, positive[[i]], layout)
    full[seq_len(horizons[[i]]), channels, drop = FALSE]
  })
}
