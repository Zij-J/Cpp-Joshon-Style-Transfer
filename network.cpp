#include "network.h"
#include "error_handler.h"
#include <typeinfo> // `typeid` keyword for C# `is` like behavior


#define DEFAULT_MAX_FEATURE_MAP 128  // make it same as max feature map yoou have for speed

// 3 -> 32 -> 64 -> 128
// 9*9 stride 1, 3*3 stide 2, 3*3 stide 2
// w*h*3 -> (w-2)*(h-2)*32 -> (w-6)*(h-6)*64 -> (w-10)*(h-10)*128 
// 3wh -> 32wh - 128(w+h) + 128 -> 64wh -48^2(w+h) + 64^2

// load network at once (for execution speed)
Network::Network() {
    // need a variable recording position where layer will be inserted (update in constructors)
    OperationLayer **inserting_layer_position = &layers; 

    // network declartion start, instances will be connected in constructors

    new Convolution(inserting_layer_position, 32, 9, 1);    // output channel amount = 32, kernel size = 9, stride = 1
    new Convolution(inserting_layer_position, 64, 3, 2);
    new Convolution(inserting_layer_position, 128, 3, 2);


    // load data
}

// free Network
Network::~Network() {
    // free whole array representing `stbi_load`ed image & our feature maps
    stbi_image_free(feature_maps.contents);    

    // free layers (base destructor `virtual`ed, can free derived)
    OperationLayer *now_layer = layers;
    while (now_layer != nullptr) {
        OperationLayer *next_layer = now_layer->next;
        delete now_layer;
        now_layer = next_layer;
    }
}


// open an image as feature maps
void Network::input_image(const string file_path) {
    // image open & update Network feature map info
    // feature map stored in 1D row-major array, from front to end: R,G,B pixel 1 then R,G,B pixel 2... (uc: unsigned char, 0-255)
    feature_maps.amount = 3;    // desired channels (RGB)
    int file_channels;
    stbi_uc *image = stbi_load(file_path.c_str(), &feature_maps.width, &feature_maps.height, &file_channels, feature_maps.amount);
    if (image == nullptr) {
        ErrorHandler::fatal_error("unable to open image " + file_path, __FILE__, __LINE__);
    }

    // calculate max pixels amount (worth to do cause ask memory takes time)
    int max_pixel_amount = 0;
    int now_feature_width = feature_maps.width, now_feature_height = feature_maps.height;
    OperationLayer *now_layer = layers;
    while (now_layer != nullptr) {

        if (typeid(now_layer).hash_code() == typeid(Convolution).hash_code()) {  // `is` Convoltion
            Convolution *conv_layer = static_cast<Convolution *>(now_layer); 
            
            now_feature_width -= conv_layer->kernel_size;     // how many moves for last column/row to get to end
            now_feature_height -= conv_layer->kernel_size;

            if (now_feature_width % conv_layer->stride != 0) {  // make sure width is factor of stride
                ErrorHandler::fatal_error("feature map width mismatch kernel size and strides, can't do convolution", __FILE__, __LINE__);
            }
            if (now_feature_height % conv_layer->stride != 0) { 
                ErrorHandler::fatal_error("feature map height mismatch kernel size and strides, can't do convolution", __FILE__, __LINE__);
            }

            now_feature_width = now_feature_width / conv_layer->stride + 1; // remaining pixel get
            now_feature_height = now_feature_height / conv_layer->stride + 1;

            // int now_max = now_feature_width * now_feature_height * ;
            // if (max_pixel_amount < ) {
            //     max_pixel_amount = ;
            // }

             
        }

        now_layer = now_layer->next;    
    }
    // get those memory if isn't enough
    feature_maps.contents = reinterpret_cast<float *>(image);
    DEBUG_PRINT(max_pixel_amount, "%d");   ///////////////// 0


    // feature_maps.contents = realloc(image, );


    // close image
    // stbi_image_free(image);
}


// output network storing image to disk (png/jpg)
void Network::output_file_image(const string file_path) const {
    // no feature maps, don't do output
    if (feature_maps.amount == 0) {
        ErrorHandler::warning("no image inputted into network, nothing outputted", __FILE__, __LINE__);
        return ;
    }

    // is png
    if (file_path.substr(file_path.length() - 3).compare("png") == 0) {
        // return 1 is success (stride_in_byte: padding between rows, usually for memory alignment)
        if (stbi_write_png(file_path.c_str(), feature_maps.width, feature_maps.height, feature_maps.amount, feature_maps.contents, 0) == 0) { 
            ErrorHandler::fatal_error("fail to save " + file_path, __FILE__, __LINE__);
        }
    }
    // is jpg
    else {
        // return 1 is success
        if (stbi_write_jpg(file_path.c_str(), feature_maps.width, feature_maps.height, feature_maps.amount, feature_maps.contents, 90) == 0) {
            ErrorHandler::fatal_error("fail to save " + file_path, __FILE__, __LINE__);
        }
    }

    ErrorHandler::success_notice(file_path + " saved", __FILE__, __LINE__);
}


// do transform, stored in network(memory)
void Network::inference() {
    // no feature maps, no inference
    if (feature_maps.amount == 0) {
        ErrorHandler::warning("no image inputted into network, no inferencing done", __FILE__, __LINE__);
        return ;
    }

    // every layer do inference, done!
    OperationLayer *now_layer = layers;
    while (now_layer != nullptr) {
        now_layer->inference();
        now_layer = now_layer->next;
    }
}



Network::Convolution::Convolution(OperationLayer ** &layer_inserting_position, int out_channel_amount, int kernel_size, int stride)
: OperationLayer(layer_inserting_position),
out_channel_amount(out_channel_amount),
kernel_size(kernel_size),
stride(stride) {

    if (stride <= 0) {
        ErrorHandler::fatal_error("stride of convolution layer must > 0", __FILE__, __LINE__);
    }

    ++total_initialized_layer_amount;
}


void Network::Convolution::inference() {
    // 
    DEBUG_PRINT(total_initialized_layer_amount--, "%d");
}

int Network::Convolution::total_initialized_layer_amount = 0;



// normal convoltion in C++
void Network::convoltion(int out_channel_num, int kernel_size, int stride) {
    // merge feature maps into one
    for (int pixel_index = 0; pixel_index < feature_maps.width * feature_maps.height; ++pixel_index) {
        int merged_value = 0;
        for (int channel_index = 0; channel_index < feature_maps.amount; ++channel_index) {
            merged_value += feature_maps.contents[pixel_index * feature_maps.amount + channel_index];
        }

        feature_maps.contents[pixel_index] = merged_value;
    }

    // every kernel
    feature_maps.amount = 1;

        // do convoltion

        // store in new feature map(old space reused)

    
    // update Network feature map info
    // DEBUG_PRINT(stride, "%d");
}