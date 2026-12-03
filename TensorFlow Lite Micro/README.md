• main.cpp implements the TensorFlow Lite Micro initialization layer, parsing model operators (Conv2D, DepthwiseConv2D, FullyConnected), setting up a 16-byte aligned 48KB internal SRAM execution Tensor Arena, and querying input/output layers.

• model_data.h contains the structured layout header with an alignas(16) unsigned char array macro workspace (g_adr_model_data) where you can paste your raw binary .tflite model compilation flatbuffer payload.

• platformio.ini updates your build directives to automatically download the underlying TFLM framework dependencies and optimize compilation paths for native Xtensa SIMD matrix parsing.
