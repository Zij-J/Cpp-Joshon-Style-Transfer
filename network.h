#ifndef NETWORK_H
#define NETWORK_H

#include <string>
#include "thirdparty/stb/stb_image.h"
#include "thirdparty/stb/stb_image_write.h"
#include "code_tester.h"

using namespace std;


class Network {
public:
    
    Network();
    ~Network();

    void inference();

    void convoltion(int out_channel_num, int kernel_size, int stride = 1);

    void transpose_convoltion();
    
    void relu();
    void instance_normalization();
    
    
    void input_image(const string file_path);
    void output_file_image(const string file_path) const;


private:
    
    typedef struct FeatureMap_t {
        // unsigned short *contents;   // 16 bits for addition of three 0-255 channel 
        float *contents;    // machine laerning usually using float & small numbers (in origin, it convert 0-255 to 0-1)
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
        virtual void inference() = 0;
        // virtual int get_total_initialized_layer_amount() const = 0;

        OperationLayer *next = nullptr; // linked-list fast&easy access point
    };

    class Convolution: public OperationLayer {
    public:
        Convolution(OperationLayer ** &layer_inserting_position, int out_channel_amount, int kernel_size, int stride = 1);
        ~Convolution() {}
    
        int get_kernel_amount() const {
            return out_channel_amount; // need to know input
        }
        void inference();
        // int get_total_initialized_layer_amount() const {}

        const int kernel_size;
        const int stride;
        

    private:
        static int total_initialized_layer_amount;
        const int out_channel_amount;
    };


    FeatureMaps feature_maps = (FeatureMaps){.contents = nullptr, .amount = 0, .width = 0, .height = 0}; // default has no feature maps
    OperationLayer *layers = nullptr;

    // kernel data structure: Godot-like Matrix(row major storage, column major calculation)
    // SquareMartix kernels; 
};


#endif