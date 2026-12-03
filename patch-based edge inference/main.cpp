#include <Arduino.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"

// Define Tile and Canvas Dimensions
#define TILE_WIDTH          64
#define TILE_HEIGHT         64
#define TILE_SIZE           (TILE_WIDTH * TILE_HEIGHT) // 4096 bytes

#define CANVAS_WIDTH        512
#define CANVAS_HEIGHT       512
#define CANVAS_SIZE         (CANVAS_WIDTH * CANVAS_HEIGHT) // 256 KB

// Mock INT8 Model Structure representing a 9-6-3 or lightweight CNN topology
struct ADRModelTensor {
    const char* model_name = "XplusVAIP_Lite_INT8";
    int8_t weights[512] __attribute__((aligned(16))); // 16-byte alignment for SIMD
    int8_t bias[16];
    int8_t threshold = 15; // Quantized anomaly detection threshold
};

// Global Pointers
uint8_t* psram_canvas_buffer = nullptr;
int8_t* sram_input_tensor   = nullptr;
ADRModelTensor adr_model;

// Function declarations
void load_mock_radiograph_to_psram();
void run_patch_inference(int x_offset, int y_offset);
void evaluate_defect_metrics(const int8_t* tile, int x_off, int y_off, int8_t inference_score);

void setup() {
    Serial.begin(115200);
    while (!Serial);

    Serial.println("\n=== Initializing ESP32-S3 N16R8 ADR Pipeline ===");

    // 1. Verify PSRAM Availability
    if (!psramInit()) {
        Serial.println("[-] PSRAM Initialization Failed! Aborting.");
        while (1);
    }
    Serial.printf("[+] Total PSRAM Size: %d KB\n", heap_caps_get_total_size(MALLOC_CAP_SPIRAM) / 1024);
    Serial.printf("[+] Free Internal SRAM: %d KB\n", heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024);

    // 2. Allocate Raw Full-Frame Canvas in External Octal PSRAM (MALLOC_CAP_SPIRAM)
    psram_canvas_buffer = (uint8_t*)heap_caps_malloc(CANVAS_SIZE, MALLOC_CAP_SPIRAM);
    if (!psram_canvas_buffer) {
        Serial.println("[-] Failed to allocate canvas buffer in PSRAM!");
        while (1);
    }
    Serial.println("[+] Allocated 256KB Radiograph Canvas in Octal PSRAM.");

    // 3. Allocate Input Tensor explicitly in Fast Internal DMA-capable SRAM (MALLOC_CAP_INTERNAL)
    sram_input_tensor = (int8_t*)heap_caps_malloc(TILE_SIZE, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!sram_input_tensor) {
        Serial.println("[-] Failed to allocate Input Tensor in Internal SRAM!");
        while (1);
    }
    Serial.println("[+] Allocated 4KB Model Input Tensor in Fast Internal SRAM.");

    // Fill the PSRAM canvas with fake radiograph structured noise and a synthetic defect
    load_mock_radiograph_to_psram();
}

void loop() {
    Serial.println("\n[!] Triggering Automated Defect Recognition Scan...");
    uint64_t start_time = esp_timer_get_time();

    int total_patches = 0;
    
    // 4. Slide window across the canvas by tile dimensions (Patch-based streaming paradigm)
    for (int y = 0; y <= (CANVAS_HEIGHT - TILE_HEIGHT); y += TILE_HEIGHT) {
        for (int x = 0; x <= (CANVAS_WIDTH - TILE_WIDTH); x += TILE_WIDTH) {
            
            // Extract patch from PSRAM directly into internal SRAM Tensor
            for (int row = 0; row < TILE_HEIGHT; row++) {
                int psram_index = ((y + row) * CANVAS_WIDTH) + x;
                int sram_index  = row * TILE_WIDTH;
                
                // Read from PSRAM, normalize/convert to INT8 signed space (-128 to 127) for inference
                sram_input_tensor[sram_index] = (int8_t)((int16_t)psram_canvas_buffer[psram_index] - 128);
            }
            
            // Execute SIMD-accelerated classification check
            run_patch_inference(x, y);
            total_patches++;
        }
    }

    uint64_t total_time = esp_timer_get_time() - start_time;
    Serial.printf("\n[+] ADR Execution Finished. Processed %d patches in %llu ms.\n", total_patches, total_time / 1000);
    
    delay(10000); // Scan every 10 seconds
}

// Emulates optimized model forward propagation using S3 128-bit Dot-Product Vector concepts
void run_patch_inference(int x_offset, int y_offset) {
    int32_t accumulator = 0;

    // ESP-NN optimization concept: Unroll loops and align pointers to execute native 8-bit MAC instructions
    for (int i = 0; i < 512; i += 4) {
        accumulator += ((int32_t)sram_input_tensor[i]     * adr_model.weights[i]);
        accumulator += ((int32_t)sram_input_tensor[i + 1] * adr_model.weights[i + 1]);
        accumulator += ((int32_t)sram_input_tensor[i + 2] * adr_model.weights[i + 2]);
        accumulator += ((int32_t)sram_input_tensor[i + 3] * adr_model.weights[i + 3]);
    }

    // Quantize scaling shift (simulating fixed-point rescaling)
    int8_t final_layer_score = (int8_t)(abs(accumulator) >> 12);

    // Evaluate against dynamic validation thresholds
    if (final_layer_score > adr_model.threshold) {
        evaluate_defect_metrics(sram_input_tensor, x_offset, y_offset, final_layer_score);
    }
}

// Edge analytics engine: Extracts localized defect characteristics on chip
void evaluate_defect_metrics(const int8_t* tile, int x_off, int y_off, int8_t inference_score) {
    long intensity_sum = 0;
    int defect_pixel_count = 0;

    // Parse the patch locally inside internal SRAM to extract physical properties
    for (int i = 0; i < TILE_SIZE; i++) {
        if (tile[i] > 40) { // Localized flaw variance threshold
            intensity_sum += tile[i];
            defect_pixel_count++;
        }
    }

    float density_variance = defect_pixel_count > 0 ? (float)intensity_sum / defect_pixel_count : 0.0f;

    // Output structured industrial telemetry markers
    Serial.printf("[ADR FLUX ALERT] Structural Anomaly Detected at Region [X: %d, Y: %d]\n", x_off, y_off);
    Serial.printf("  ├── Confidence Score : %d\n", inference_score);
    Serial.printf("  ├── Est. Defect Area : %d sq-pixels\n", defect_pixel_count);
    Serial.printf("  └── Density Variance : %.2f\n", density_variance);
}

void load_mock_radiograph_to_psram() {
    // Generate structural base noise directly inside PSRAM
    for (int i = 0; i < CANVAS_SIZE; i++) {
        psram_canvas_buffer[i] = (uint8_t)random(30, 45); 
    }

    // Inject a high-contrast mock casting crack / inclusion anomaly around coordinates (130, 260)
    int defect_start_x = 130;
    int defect_start_y = 260;
    for (int target_y = defect_start_y; target_y < defect_start_y + 35; target_y++) {
        for (int target_x = defect_start_x; target_x < defect_start_x + 12; target_x++) {
            int index = (target_y * CANVAS_WIDTH) + target_x;
            psram_canvas_buffer[index] = (uint8_t)random(210, 255); // Severe density void
        }
    }
    
    // Initialize mock model weights array with a synthetic activation footprint
    for (int i = 0; i < 512; i++) {
        adr_model.weights[i] = (int8_t)((i % 3 == 0) ? 4 : -2);
    }
    Serial.println("[+] Mock NDT Radiograph generated and weights array initialized.");
}