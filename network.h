#ifndef NETWORK_H
#define NETWORK_H

#include <string>
#include "thirdparty/stb/stb_image.h"
#include "thirdparty/stb/stb_image_write.h"
#include "code_tester.h"

using namespace std;


class Network {
public:
    
    Network(int input_channel_amount, string model_path);
    ~Network();

    void inference();


    void transpose_convoltion();
    
    void relu();
    void instance_normalization();
    
    
    void input_image(string file_path);
    void output_file_image(string file_path);


private:
    
    typedef struct FeatureMap_t {
        // unsigned short *contents;   // 16 bits for addition of three 0-255 channel 
        float *contents_front;   // double buffer(show)  // machine laerning usually using float & small numbers (in origin, it convert 0-255 to 0-1)
        float *contents_back;    // double buffer(prepare)
        int amount;
        int width;
        int height;
    } FeatureMaps;


    class OperationLayer {
    public:
        OperationLayer(OperationLayer ** &layer_inserting_position) { // insert `this` in position, update inserting position
            *layer_inserting_position = this; // insert `this` in
            layer_inserting_position = &next; // next position is `this->next`
        }
        virtual ~OperationLayer() {}    // allow overrid + be called when derived destructor calls
        virtual void inference(Network *in_network) = 0;

        OperationLayer *next = nullptr; // linked-list fast&easy access point
    };

    class Convolution: public OperationLayer {
    public:
        Convolution(OperationLayer ** &layer_inserting_position, FILE *model_file, int &in_channel_counter, int out_channel_amount, int kernel_size, int stride = 1, int reflect_padding_amount = 0);
        ~Convolution();
        void inference(Network *network);

        const int kernel_size;
        const int stride;
        const int in_channel_amount;
        const int out_channel_amount;
        const int reflect_padding_amount;
        
    private:
        static int total_initialized_layer_amount;
        float *kernels = nullptr;
        float *biases = nullptr;
    };

    class InstanceNormalization: public OperationLayer {
    public:
        InstanceNormalization(OperationLayer ** &layer_inserting_position, FILE *model_file, const int &in_channel_counter, bool is_affine);
        ~InstanceNormalization();
        void inference(Network *network);

    private:
        static int total_initialized_layer_amount;
        const bool is_affine;
        float *weights = nullptr;
        float *biases = nullptr;
    };

    class ReLU: public OperationLayer {
    public:
        ReLU(OperationLayer ** &layer_inserting_position): OperationLayer(layer_inserting_position) {++total_initialized_layer_amount;}
        ~ReLU() {}
        void inference(Network *network);
    
    private:
        static int total_initialized_layer_amount;
    };


    class ResidualBlock: public OperationLayer { // Residual Block has special inference process, need to be class
    public:
        ResidualBlock(OperationLayer ** &layer_inserting_position, FILE *model_file, int &in_channel_counter);
        ~ResidualBlock();
        void inference(Network *network);

    private:
        static int total_initialized_layer_amount;
        OperationLayer *layers = nullptr;
    };

    
    class Upsampling: public OperationLayer {   // 'nearest' upsampling of pytorch, scaling = 2
    public:
        Upsampling(OperationLayer ** &layer_inserting_position, const int &in_channel_counter,int scaling_factor): 
        OperationLayer(layer_inserting_position), 
        scaling_factor(scaling_factor), 
        out_channel_amount(in_channel_counter) {
            ++total_initialized_layer_amount;
        }
        ~Upsampling() {}
        void inference(Network *network);

        const int scaling_factor;
        const int out_channel_amount;   // for calculating total max buffer needed

    private:
        static int total_initialized_layer_amount;
    };


    // double buffer technique, swap to preserve front to back, then can write data to new front
    void swap_feature_contents_buffers() {
        float *temp = feature_maps.contents_back; 
        feature_maps.contents_back = feature_maps.contents_front;
        feature_maps.contents_front = temp; 
    }

    FeatureMaps feature_maps = (FeatureMaps){.contents_front = nullptr, .contents_back = nullptr, .amount = 0, .width = 0, .height = 0}; // default has no feature maps
    OperationLayer *layers = nullptr;

    // kernel data structure: Godot-like Matrix(row major storage, column major calculation)
    // SquareMartix kernels; 
};


#endif