# Which tensor runtime each native port runs on.
#
# zutsfm's runtime is zulm (zulm's design, D33): it drops `torch` before
# 0.1.0, one port at a time. Toto moved in Stage 8, Chronos-2 in Stage 9
# and TimesFM in Stage 10, so every native port now runs on zulm; Stage 11
# removes `torch` and this switch with it. Until then the architecture
# decides, so a native handle needs no LibTorch at any step: its weights
# are read by zulm and it runs on zulm.

zuk_zulm_architectures <- function() c("toto2", "chronos2", "timesfm")

zuk_arch_runtime <- function(architecture) {
  if (length(architecture) == 1L && architecture %in% zuk_zulm_architectures()) {
    "zulm"
  } else {
    "torch"
  }
}

# The device a handle is constructed on. zulm is CPU-only until it has a
# GPU backend, so a zulm port resolves every request to the CPU: "auto"
# quietly, an accelerator with the warning an unavailable one already gets
# from zuk_resolve_device(). Invalid strings still fail there.
zuk_resolve_runtime_device <- function(device, runtime) {
  if (!identical(runtime, "zulm")) {
    return(zuk_resolve_device(device))
  }
  requested <- device %||% getOption("zuk.device", "auto")
  if (!is_valid_device(requested)) {
    return(zuk_resolve_device(requested))
  }
  if (!requested %in% c("auto", "cpu")) {
    cli::cli_warn(c(
      "Requested device {.val {requested}} is not available; falling back to {.val cpu}.",
      "i" = "This model runs on zulm, which has no GPU backend yet."
    ))
  }
  "cpu"
}
