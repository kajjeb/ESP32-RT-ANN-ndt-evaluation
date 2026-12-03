#ifndef MODEL_DATA_H_
#define MODEL_DATA_H_

// This alignment matches the allocation requirements for TensorFlow Lite Micro execution tensors.
// Replace the contents of this array with your exported, INT8 quantized .tflite flatbuffer byte array.
alignas(16) const unsigned char g_adr_model_data[] = {
    0x1c, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33, 0x14, 0x00, 0x20, 0x00,
    // ... [Truncated for layout initialization placeholder] ...
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01
};
const unsigned int g_adr_model_data_len = 24;

#endif // MODEL_DATA_H_
