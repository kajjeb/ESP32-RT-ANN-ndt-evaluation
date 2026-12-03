#include <Arduino.h>
#include "model_data.h"

// TensorFlow Lite for Microcontrollers Core Headers
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Define Tensor Arena allocation bounds
// 48KB is typically safe for lightweight INT8 64x64 patch convolution nets
#define TENSOR_ARENA_SIZE  (48 * 1024)

// Global TFLM pointers
const tflite::Model*      tfl_model       = nullptr;
tflite::MicroInterpreter* tfl_interpreter = nullptr;
TfLiteTensor*             input_tensor    = nullptr;
TfLiteTensor*             output_tensor   = nullptr;

// Allocate the main scratchpad arena in fast Internal SRAM to avoid memory fetch bottlenecks
alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE] __attribute__((section(".internal_ram")));

// Op Resolver configuration
static tflite::MicroMutableOpResolver<5> micro_op_resolver;

void init_tflite_pipeline() {
    Serial.println("[*] Loading TFLite Flatbuffer model layout...");
    
    // 1. Map model flatbuffer byte layout
    tfl_model = tflite::GetModel(g_adr_model_data);
    if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("[-] Model schema version mismatch! Expected %d, got %d\n", 
                      TFLITE_SCHEMA_VERSION, tfl_model->version());
        while(1);
    }

    // 2. Register required INT8 quantized operations to save flash footprint
    micro_op_resolver.AddConv2D();
    micro_op_resolver.AddDepthwiseConv2D();
    micro_op_resolver.AddReshape();
    micro_op_resolver.AddFullyConnected();
    micro_op_resolver.AddDequantize();

    // 3. Initialize interpreter instance inside the Tensor Arena
    static tflite::MicroInterpreter static_interpreter(
        tfl_model, micro_op_resolver, tensor_arena, TENSOR_ARENA_SIZE);
    tfl_interpreter = &static_interpreter;

    // 4. Allocate memory maps for internal tensor dimensions
    TfLiteStatus allocate_status = tfl_interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        Serial.println("[-] Error: Tensor Arena allocation failed!");
        while(1);
    }

    // 5. Connect variables to structural pointer addresses
    input_tensor  = tfl_interpreter->input(0);
    output_tensor = tfl_interpreter->output(0);

    Serial.println("[+] TensorFlow Lite Micro initialization layer successful.");
    Serial.printf("  ├── Input Type     : %d (Expected 3 = kTfLiteInt8)\n", input_tensor->type);
    Serial.printf("  ├── Input Dimensions: %d dims\n", input_tensor->dims->size);
    Serial.printf("  └── Patch Bounds    : [%d x %d]\n", input_tensor->dims->data[1], input_tensor->dims->data[2]);
}

void setup() {
    Serial.begin(115200);
    while(!Serial);
    
    Serial.println("\n=== ESP32-S3 Edge ADR TFLM Initializer ===");
    init_tflite_pipeline();
}

void loop() {
    // Pipeline execution hooks go here
    delay(5000);
}
