Complete production-ready C++ / PlatformIO script demonstrates how to run patch-based edge inference for ADR. It streams a 64x64 pixel grayscale tile from an image buffer allocated in external 8MB Octal PSRAM into an optimized, INT8-quantized model input tensor located in fast internal SRAM.
It leverages the native ESP-NN operations optimized for the ESP32-S3's 128-bit AI SIMD instructions to calculate patch metrics and defect telemetry.

https://share.google/aimode/QNZyAup3Lf8iSBOEK
