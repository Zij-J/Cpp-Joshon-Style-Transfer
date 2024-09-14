#include "network.h"
#include "error_handler.h"
#include <typeinfo> // `typeid` keyword for C# `is` like behavior
#include <cmath>    // sqrt

#define DEFAULT_MAX_FEATURE_MAP 128  // make it same as max feature map yoou have for speed

// close print messages when a layer fininsh calculation
// #undef DEBUG_PRINT
// #define DEBUG_PRINT(n, conversion_spceifier) ;
#define TEST_OUPUT_LAYER_NUM 0
// #define TEST_OUPUT_CHANNEL_NUM 32

// input image tensor normalizing values from ImageNet
#define RED_NORMALIZE_MEAN 0.485f
#define GREEN_NORMALIZE_MEAN 0.456f
#define BLUE_NORMALIZE_MEAN 0.406f
#define RED_NORMALIZE_STD 0.229f
#define GREEN_NORMALIZE_STD 0.224f
#define BLUE_NORMALIZE_STD 0.225f

// 3 -> 32 -> 64 -> 128 
// 9*9 stride 1, 3*3 stide 2, 3*3 stide 2
// w*h*3 -> (w-2)*(h-2)*32 -> (w-6)*(h-6)*64 -> (w-10)*(h-10)*128 
// 3wh -> 32wh - 128(w+h) + 128 -> 64wh -48^2(w+h) + 64^2

// load network at once (for execution speed)
Network::Network(int input_channel_amount, string model_path) {
    // variables used/update in constructors
    OperationLayer **inserting_layer_position = &layers;    // recording position where layer will be
    FILE *model_file = fopen(model_path.c_str(), "rb");      // weight file(binary)
    if (model_file == nullptr) {
        ErrorHandler::fatal_error("can't open model file " + model_path, __FILE__, __LINE__);
    }
    int in_channel_counter = input_channel_amount;          // rename for clarity

    // network declartion start, instances will be connected in constructors

    // down sampling
    new Convolution(inserting_layer_position, model_file, in_channel_counter, 32, 9, 1, 4);    // output channel amount = 32, kernel size = 9, stride = 1, reflect_padding_amount = 4
    new InstanceNormalization(inserting_layer_position, model_file, in_channel_counter, true);
    new ReLU(inserting_layer_position);

    new Convolution(inserting_layer_position, model_file, in_channel_counter, 64, 3, 2, 1);        // output channel amount = 64, kernel size = 3, stride = 2
    new InstanceNormalization(inserting_layer_position, model_file, in_channel_counter, true);
    new ReLU(inserting_layer_position);

    new Convolution(inserting_layer_position, model_file, in_channel_counter, 128, 3, 2, 1);        // output channel amount = 128, kernel size = 3, stride = 2
    new InstanceNormalization(inserting_layer_position, model_file, in_channel_counter, true);
    new ReLU(inserting_layer_position);

    // Residual Blocks
    new ResidualBlock(inserting_layer_position, model_file, in_channel_counter);
    new ResidualBlock(inserting_layer_position, model_file, in_channel_counter);
    new ResidualBlock(inserting_layer_position, model_file, in_channel_counter);
    new ResidualBlock(inserting_layer_position, model_file, in_channel_counter);
    new ResidualBlock(inserting_layer_position, model_file, in_channel_counter);

    // upsampling
    new Upsampling(inserting_layer_position, in_channel_counter, 2);    // scaling factor = 2
    new Convolution(inserting_layer_position, model_file, in_channel_counter, 64, 3, 1, 1);   // output channel amount = 64, kernel size = 3, stride = 1, reflect_padding_amount = 1
    new InstanceNormalization(inserting_layer_position, model_file, in_channel_counter, true);
    new ReLU(inserting_layer_position);

    new Upsampling(inserting_layer_position, in_channel_counter, 2);    // scaling factor = 2
    new Convolution(inserting_layer_position, model_file, in_channel_counter, 32, 3, 1, 1);   // output channel amount = 64, kernel size = 3, stride = 1, reflect_padding_amount = 1
    new InstanceNormalization(inserting_layer_position, model_file, in_channel_counter, true);
    new ReLU(inserting_layer_position);

    new Convolution(inserting_layer_position, model_file, in_channel_counter, 3, 9, 1, 4); // output channel amount = 64, kernel size = 9, stride = 1, reflect_padding_amount = 4

    // close weight file
    fclose(model_file);
}

// free Network
Network::~Network() {
    // free whole array representing `stbi_load`ed image & our feature maps
    stbi_image_free(feature_maps.contents_front);    // can be used as normal free
    stbi_image_free(feature_maps.contents_back);    

    // free layers (base destructor `virtual`ed, can free derived)
    OperationLayer *now_layer = layers;
    while (now_layer != nullptr) {
        OperationLayer *next_layer = now_layer->next;
        delete now_layer;
        now_layer = next_layer;
    }
}


// open an image as feature maps
void Network::input_image(string file_path) {
    // image open & update Network feature map info
    // feature map stored in 1D row-major array, from front to end: R,G,B pixel 1 then R,G,B pixel 2... (uc: unsigned char, 0-255)
    feature_maps.amount = 3;    // desired channels (RGB)
    int file_channels;
    stbi_uc *image = stbi_load(file_path.c_str(), &feature_maps.width, &feature_maps.height, &file_channels, feature_maps.amount);
    if (image == nullptr) {
        ErrorHandler::fatal_error("unable to open image " + file_path, __FILE__, __LINE__);
    }


    // convert 8 bits unsigned char array to 32 bits float array (**tensor form**,  **planar storage**)
    int total_pixel_amount = feature_maps.width * feature_maps.height * feature_maps.amount;
    feature_maps.contents_back = static_cast<float *>(realloc(image, sizeof(float) * total_pixel_amount));
    feature_maps.contents_front = static_cast<float *>(malloc(sizeof(float) * total_pixel_amount));
    if (feature_maps.contents_front == nullptr || feature_maps.contents_back == nullptr) {
        ErrorHandler::fatal_error("insufficient memory for opening image", __FILE__, __LINE__);
    }
    image = reinterpret_cast<stbi_uc *>(feature_maps.contents_back); // avoid realloc changing memory pos
    // value & planar rearrangement (back to front)
    int real_pixel_amount = feature_maps.width * feature_maps.height; // real pixel amount(RGB as 1)
    for (int i = 0; i < real_pixel_amount; ++i) {  // to planar (NEED DOUBLE BUFFER to not overwrite origin)
        // image[i] = static_cast<float>(image[i]) / 255.0f; // to tensor (normalized)
        feature_maps.contents_front[i] = (static_cast<float>(image[i * feature_maps.amount]) / 255.0f - RED_NORMALIZE_MEAN) / RED_NORMALIZE_STD; // red (0,3,6 to first 0,1,2)
        feature_maps.contents_front[real_pixel_amount + i] = (static_cast<float>(image[1 + i * feature_maps.amount]) / 255.0f - GREEN_NORMALIZE_MEAN) / GREEN_NORMALIZE_STD; // green (1,4,7 to second 0,1,2)
        feature_maps.contents_front[2 * real_pixel_amount + i] = (static_cast<float>(image[2 + i * feature_maps.amount]) / 255.0f - BLUE_NORMALIZE_MEAN) / BLUE_NORMALIZE_STD; // green (2,5,8 to third 0,1,2)
    }


    // calculate max pixels amount (worth to do cause ask memory takes time)
    int max_pixel_amount = 0;
    int now_layer_index = 0, now_feature_width = feature_maps.width, now_feature_height = feature_maps.height;
    OperationLayer *now_layer = layers;
    while (now_layer != nullptr) {

        if (typeid(*now_layer).hash_code() == typeid(Convolution).hash_code()) {  // `now_layer` is `Convoltion`
            Convolution *conv_layer = static_cast<Convolution *>(now_layer); 
            
            now_feature_width -= conv_layer->kernel_size;     // how many moves for last column/row to get to end
            now_feature_height -= conv_layer->kernel_size;

            now_feature_width = (now_feature_width + 2 * conv_layer->reflect_padding_amount) / conv_layer->stride + 1 ;     // remaining pixel get (if Convolution can't scan whole image, it'll simply stop, discarding the edge)
            now_feature_height = (now_feature_height + 2 * conv_layer->reflect_padding_amount) / conv_layer->stride + 1;

            int now_max_pixels = (now_feature_width * now_feature_height) * conv_layer->out_channel_amount; // a output = every input has kerenl, sum them (so no input channel amount needed)
            if (max_pixel_amount < now_max_pixels) {
                max_pixel_amount = now_max_pixels;
            }
        }
        else if (typeid(*now_layer).hash_code() == typeid(Upsampling).hash_code()) {  // `now_layer` is `Upsampling`
            Upsampling *up_layer = static_cast<Upsampling *>(now_layer); 

            now_feature_width *= up_layer->scaling_factor;
            now_feature_height *= up_layer->scaling_factor;

            int now_max_pixels = (now_feature_width * now_feature_height) * up_layer->out_channel_amount; // a output = every input has kerenl, sum them (so no input channel amount needed)
            if (max_pixel_amount < now_max_pixels) {
                max_pixel_amount = now_max_pixels;
            }
        }

        now_layer = now_layer->next;  
        ++now_layer_index;  
    }

    // get those memory if isn't enough
    DEBUG_PRINT(total_pixel_amount, "%d");
    DEBUG_PRINT(max_pixel_amount, "%d");
    if (total_pixel_amount < max_pixel_amount) {
        feature_maps.contents_front = static_cast<float *>(realloc(feature_maps.contents_front, sizeof(float) * max_pixel_amount));
        feature_maps.contents_back = static_cast<float *>(realloc(feature_maps.contents_back, sizeof(float) * max_pixel_amount));
        if (feature_maps.contents_front == nullptr || feature_maps.contents_back == nullptr) {
            ErrorHandler::fatal_error("insufficient memory for opening image", __FILE__, __LINE__);
        }
    }

    // don't close image, we "realloc" image memory, need keeping them
    // stbi_image_free(image);
}


// output network storing image(contents_back) to disk (png/jpg), no `const`: using double buffer, `contents_back` may differ
void Network::output_file_image(string file_path) {
    // no feature maps, don't do output
    if (feature_maps.amount == 0) {
        ErrorHandler::warning("no image inputted into network, nothing outputted", __FILE__, __LINE__);
        return ;
    }

    // rearrange 32 bits float value back to 8 bits unsigned char array(**float form**, **interleaved storage**)
    int real_pixel_amount = feature_maps.width * feature_maps.height;
    swap_feature_contents_buffers();   // preserve original `contents_front`
    stbi_uc *image = reinterpret_cast<stbi_uc *>(feature_maps.contents_front);
    for (int i = 0; i < real_pixel_amount; ++i) { // to interleaved (NEED DOUBLE BUFFER to not overwrite origin)
        // image[i] = static_cast<stbi_uc>(feature_maps.contents_back[i] * 255.0f); // to normal float
        image[i * feature_maps.amount] = static_cast<stbi_uc>((feature_maps.contents_back[i]  * RED_NORMALIZE_STD + RED_NORMALIZE_MEAN) * 255.0f); // red (0,1,2 to 0,3,6)
        image[1 + i * feature_maps.amount] = static_cast<stbi_uc>((feature_maps.contents_back[real_pixel_amount + i] * GREEN_NORMALIZE_STD + GREEN_NORMALIZE_MEAN) * 255.0f); // green (second 0,1,2 to 1,4,7)
        image[2 + i * feature_maps.amount] = static_cast<stbi_uc>((feature_maps.contents_back[2 * real_pixel_amount + i] * BLUE_NORMALIZE_STD + BLUE_NORMALIZE_MEAN) * 255.0f); // blue (third 0,1,2 to 2,5,8)
    }

    // is png
    if (file_path.substr(file_path.length() - 3).compare("png") == 0) {
        // return 1 is success (stride_in_byte: number of bytes between first row and the second)
        if (stbi_write_png(file_path.c_str(), feature_maps.width, feature_maps.height, feature_maps.amount, image, feature_maps.width * 3) == 0) { 
            ErrorHandler::fatal_error("fail to save " + file_path, __FILE__, __LINE__);
        }
    }
    // is jpg
    else {
        // return 1 is success
        if (stbi_write_jpg(file_path.c_str(), feature_maps.width, feature_maps.height, feature_maps.amount, image, 90) == 0) {
            ErrorHandler::fatal_error("fail to save " + file_path, __FILE__, __LINE__);
        }
    }

    swap_feature_contents_buffers();   // swap original `content_front` back
    ErrorHandler::success_notice(file_path + " saved", __FILE__, __LINE__);
}


// do transform, stored in network(memory)
void Network::inference() {
    // no feature maps, no inference
    if (feature_maps.amount == 0) {
        ErrorHandler::warning("no image inputted into network, no inferencing done", __FILE__, __LINE__);
        return ;
    }

    int layer_num = 0;

    // every layer do inference, done!
    OperationLayer *now_layer = layers;
    while (now_layer != nullptr) {
        now_layer->inference(this);
        now_layer = now_layer->next;


        // save indivual channels
        if (layer_num == TEST_OUPUT_LAYER_NUM) {
            for (int i = 0; i < feature_maps.amount; ++i) {
                string output_str = "test_outputs/conv0_" + to_string(i) + ".png";
                stbi_uc image[feature_maps.width * feature_maps.height];
                float *ori_image = &feature_maps.contents_front[i * feature_maps.width * feature_maps.height];
                for (int i = 0; i < feature_maps.width * feature_maps.height; ++i) { // value rearrangement
                    float noraml_value = ori_image[i] * 255.0f; // to normal float
                    if (noraml_value > 255.0f) // clipping (needed!)
                        noraml_value = 255.0f;
                    if (noraml_value < 0.0f)
                        noraml_value = 0.0f;

                    image[i] = static_cast<stbi_uc>(noraml_value); 
                }

                if (stbi_write_png(output_str.c_str(), feature_maps.width, feature_maps.height, 1, image, feature_maps.width) == 0) { 
                    ErrorHandler::fatal_error("fail to save " + output_str, __FILE__, __LINE__);
                }
            }
        }

        ++layer_num;
    }
}


// reflect_padding_amount: surround input with `reflect_padding_amount` reflected pixels
Network::Convolution::Convolution(OperationLayer ** &layer_inserting_position, FILE *model_file, int &in_channel_counter, int out_channel_amount, int kernel_size, int stride, int reflect_padding_amount)
: OperationLayer(layer_inserting_position),
kernel_size(kernel_size),
stride(stride),
in_channel_amount(in_channel_counter),
out_channel_amount(out_channel_amount),
reflect_padding_amount(reflect_padding_amount) {

    if (stride <= 0) {
        ErrorHandler::fatal_error("stride of convolution layer must > 0", __FILE__, __LINE__);
    }

    // get memories
    size_t kernel_pixel_needed = kernel_size * kernel_size * in_channel_amount * out_channel_amount;     
    kernels = static_cast<float *>(malloc(sizeof(float) * kernel_pixel_needed));
    biases = static_cast<float *>(malloc(sizeof(float) * out_channel_amount));
    if (kernels == nullptr || biases == nullptr) {
        ErrorHandler::fatal_error("insufficient memory for convoltion " + to_string(total_initialized_layer_amount), __FILE__, __LINE__);
    }

    // load model file (.model to .bin)
    if (fread(kernels, sizeof(float), kernel_pixel_needed, model_file) < kernel_pixel_needed) {
        ErrorHandler::fatal_error("model in file and model constructed mismatched in convoltion " + to_string(total_initialized_layer_amount), __FILE__, __LINE__);
    }
    if (fread(biases, sizeof(float), out_channel_amount, model_file) < static_cast<size_t>(out_channel_amount)) {
        ErrorHandler::fatal_error("model in file and model constructed mismatched in convoltion " + to_string(total_initialized_layer_amount), __FILE__, __LINE__);
    }
    
    in_channel_counter = out_channel_amount; // next input has more channel now
    ++total_initialized_layer_amount;   // ++init index
}

Network::Convolution::~Convolution() {
    free(kernels);
    free(biases);
}


// normal Convolution in C++
void Network::Convolution::inference(Network *network) {

    if (network->feature_maps.width < kernel_size || network->feature_maps.height < kernel_size) {
        ErrorHandler::fatal_error("input size of convolution layer too small", __FILE__, __LINE__);
    }

    // preserve data, then do calculation
    network->swap_feature_contents_buffers();
    
    // every kernel
    // for (int kernel_index = 0; kernel_index < out_channel_amount; ++kernel_index) {
    //     // every input channels
    //     for (int in_channel_index = 0; in_channel_index < in_channel_amount; ++in_channel_index) {
    //         // do convoltion
    //         // kernels[in_channel_index] * network->feature_maps.contents_back[in_channel_index];

    //         // input channel number >= kernel number, can directly store in input memories
    //         // input channel number < kernel number, ??? calculation? (**not important for now**)

    //         // plus bias

    //     }
    //     // merge input channels into one
    // }

    

    // int out_width = (network->feature_maps.width - kernel_size) / stride + 1 ;
    // int out_width = (network->feature_maps.width + 2 * reflect_padding_amount - kernel_size + 1) / stride;
    int out_width = (network->feature_maps.width + 2 * reflect_padding_amount - kernel_size) / stride + 1;
    // int out_height = (network->feature_maps.height - kernel_size) / stride + 1 ;
    int out_height = (network->feature_maps.height + 2 * reflect_padding_amount - kernel_size) / stride + 1;
    int in_width_index = -reflect_padding_amount, in_height_index = -reflect_padding_amount; // started from left-upmost pixel of input

    int in_index_width_bound = network->feature_maps.width + reflect_padding_amount - kernel_size + 1; 
    // int in_index_width_bound = network->feature_maps.width - kernel_size + 1;   // -kernel_size: indeces available before first out-of-bound(width), +1: first uable to fit kernel_size
    int in_index_height_bound = network->feature_maps.height + reflect_padding_amount - kernel_size + 1; // +reflect_padding_amount: we started from -reflect_padding_amount to width + reflect_padding_amount
    // int in_index_height_bound = network->feature_maps.height - kernel_size + 1;
    int feature_width_as_index = network->feature_maps.width -1;
    int feature_height_as_index = network->feature_maps.height -1;

    float *now_kernel = kernels;
    float *now_bias = biases;

    // for every pixel in output
    for (int out_index = 0; out_index < out_width * out_height * out_channel_amount; ++out_index) {

        // get correspond left-upmost pixel of input
        // int in_left_up_index = network->feature_maps.width * in_height_index + in_width_index;

        // for every in channels (has corresponding kernel)
        float sum = 0; 
        for (int in_channel_index = 0; in_channel_index < network->feature_maps.amount; ++in_channel_index) {

            // get corresponding kernel, input feature contents
            float *now_in_kernel = now_kernel + kernel_size * kernel_size * in_channel_index;    // In0_Out0, In1_Out0, In2_Out0, ... (ensured is this)
            // float *now_in_kernel = now_kernel + kernel_size * kernel_size * out_channel_amount * in_channel_index;  // In0_Out0, In0_Out1, In0_Out2, ...
            float *now_in_content = &network->feature_maps.contents_back[network->feature_maps.width * network->feature_maps.height * in_channel_index];

            // one n*n convolution (reflection padding + bias)
            for (int conv_height_index = 0; conv_height_index < kernel_size; ++conv_height_index) {
                
                int now_in_height_index = in_height_index + conv_height_index;
                // if (now_in_height_index < 0 || now_in_height_index >= network->feature_maps.height) { // zero padding
                //     continue;
                // }
                if (now_in_height_index < 0) { // reflection padding
                    now_in_height_index = -now_in_height_index;
                }
                if (now_in_height_index > feature_height_as_index) { // reflection padding
                    now_in_height_index = feature_height_as_index - (now_in_height_index - feature_height_as_index);
                }

                for (int conv_width_index = 0; conv_width_index < kernel_size; ++conv_width_index) {

                    int now_in_width_index = in_width_index + conv_width_index;
                    // if (now_in_width_index < 0 || now_in_width_index >= network->feature_maps.width) { // zero padding
                    //     continue;
                    // }
                    if (now_in_width_index < 0) { // reflection padding
                        now_in_width_index = -now_in_width_index;
                    }
                    if (now_in_width_index > feature_width_as_index) { // reflection padding
                        now_in_width_index = feature_width_as_index - (now_in_width_index - feature_width_as_index);
                    }
                    
                    // int now_in_index = in_left_up_index + network->feature_maps.width * conv_height_index + conv_width_index;
                    
                    // sum += now_in_kernel[kernel_size * conv_height_index + conv_width_index] * now_in_content[now_in_index];
                    sum += now_in_kernel[kernel_size * conv_height_index + conv_width_index] * now_in_content[network->feature_maps.width * now_in_height_index + now_in_width_index];
                    // if (in_channel_index == 2)
                    //     sum += 0.1f * now_in_content[now_in_index];
                    // if (in_channel_index == 0)
                    //     sum += 0.2f * now_in_content[now_in_index];
                    // sum = now_in_content[now_in_index];
                }
            }
        } 
        network->feature_maps.contents_front[out_index] = sum + *now_bias;
        // network->feature_maps.contents_front[out_index] = sum;

        // update width & height index
        in_width_index += stride;
        if (in_width_index == in_index_width_bound)  {   // can't go left, next row
            in_width_index = -reflect_padding_amount;
            in_height_index += stride;

            if (in_height_index == in_index_height_bound) { // can't go down, now kernel finished convolution 
                in_height_index = -reflect_padding_amount;
                now_kernel += kernel_size * kernel_size * network->feature_maps.amount; // In0_Out0, In1_Out0, In2_Out0, ...
                ++now_bias;
                // now_kernel += kernel_size * kernel_size; // In0_Out0, In0_Out1, In0_Out2, ...
            }
        }
    }

    // store in new feature map(old space reused)

    // merge feature maps into one
    // for (int pixel_index = 0; pixel_index < feature_maps.width * feature_maps.height; ++pixel_index) {
    //     int merged_value = 0;
    //     for (int channel_index = 0; channel_index < feature_maps.amount; ++channel_index) {
    //         merged_value += feature_maps.contents[pixel_index * feature_maps.amount + channel_index];
    //     }

    //     feature_maps.contents[pixel_index] = merged_value;
    // }

    
    // update Network feature map info
    network->feature_maps.amount = out_channel_amount;
    network->feature_maps.width = out_width;
    network->feature_maps.height = out_height;


    
    DEBUG_PRINT(Convolution::total_initialized_layer_amount--, "%d");   
}

int Network::Convolution::total_initialized_layer_amount = 0;




Network::InstanceNormalization::InstanceNormalization(OperationLayer ** &layer_inserting_position, FILE *model_file, const int &in_channel_counter, bool is_affine):
OperationLayer(layer_inserting_position),
is_affine(is_affine) {

    // rename for clarity + remove `const` (`fread` don't provide `const`)
    int in_channel_amount = in_channel_counter;

    // only is_affine need to read
    if (is_affine) {
        // get memories
        weights = static_cast<float *>(malloc(sizeof(float) * in_channel_amount));
        biases = static_cast<float *>(malloc(sizeof(float) * in_channel_amount));
        if (weights == nullptr || biases == nullptr) {
            ErrorHandler::fatal_error("insufficient memory for convoltion " + to_string(total_initialized_layer_amount), __FILE__, __LINE__);
        }

        // load model file (.model to .bin)
        if (fread(weights, sizeof(float), in_channel_amount, model_file) < static_cast<size_t>(in_channel_amount)) {
            ErrorHandler::fatal_error("model in file and model constructed mismatched in Instance Normalization " + to_string(total_initialized_layer_amount), __FILE__, __LINE__);
        }
        if (fread(biases, sizeof(float), in_channel_amount, model_file) < static_cast<size_t>(in_channel_amount)) {
            ErrorHandler::fatal_error("model in file and model constructed mismatched in Instance Normalization " + to_string(total_initialized_layer_amount), __FILE__, __LINE__);
        }
    }

    ++total_initialized_layer_amount;   // ++init index
}


Network::InstanceNormalization::~InstanceNormalization() {
    free(weights);
    free(biases);
}


void Network::InstanceNormalization::inference(Network *network) {

    // channel-wise variable
    int feature_map_total_pixels = network->feature_maps.width * network->feature_maps.height;
    float *value_mean_differ_storage = network->feature_maps.contents_back; // utilize double buffer to store every `value - mean` of pixels 
    float *now_weight = weights;
    float *now_bias = biases;

    // every channel
    for (int channel_index = 0; channel_index < network->feature_maps.amount; ++channel_index) {

        float *now_feature_map = &network->feature_maps.contents_front[feature_map_total_pixels * channel_index];

        // calculate mean
        float mean = 0;
        for (int i = 0; i < feature_map_total_pixels; ++i) {
            mean += now_feature_map[i];
        }
        mean /= static_cast<float>(feature_map_total_pixels);

        // calculate std
        float std = 0;
        for (int i = 0; i < feature_map_total_pixels; ++i) {
            value_mean_differ_storage[i] = now_feature_map[i] - mean;
            std += value_mean_differ_storage[i] * value_mean_differ_storage[i] + 0.00001f;  // 0.00001f: pytorch eps https://pytorch.org/docs/stable/generated/torch.nn.InstanceNorm2d.html
        }
        std /= static_cast<float>(feature_map_total_pixels);
        std = sqrtf(std);
    

        // normalization
        for (int i = 0; i < feature_map_total_pixels; ++i) {
            now_feature_map[i] = value_mean_differ_storage[i] / std;    // reused calculated value_mean_differ

            // affine transform if needed
            if (is_affine) {
                now_feature_map[i] = now_feature_map[i] * *now_weight + *now_bias;
                // now_feature_map[i] = now_feature_map[i] * *now_weight;
            }
        }

        // next affine transform
        if (is_affine) {
            ++now_weight;
            ++now_bias;
        }
    }

    DEBUG_PRINT(InstanceNormalization::total_initialized_layer_amount--, "%d");
}

int Network::InstanceNormalization::total_initialized_layer_amount = 0;




void Network::ReLU::inference(Network *network) {

    int all_total_pixels = network->feature_maps.width * network->feature_maps.height * network->feature_maps.amount;
    
    for (int i = 0; i < all_total_pixels; ++i) {
        if (network->feature_maps.contents_front[i] < 0) {  // < 0 become 0
            network->feature_maps.contents_front[i] = 0;
        }
    }

    DEBUG_PRINT(ReLU::total_initialized_layer_amount--, "%d");
}

int Network::ReLU::total_initialized_layer_amount = 0;




Network::ResidualBlock::ResidualBlock(OperationLayer ** &layer_inserting_position, FILE *model_file, int &in_channel_counter):
OperationLayer(layer_inserting_position) {
    
    OperationLayer **owned_inserting_layer_position = &layers;    // recording owned position where layer will be
    int out_channel_number = in_channel_counter;    // rename for clarity

    // new owned preset layers
    new Convolution(owned_inserting_layer_position, model_file, in_channel_counter, out_channel_number, 3, 1, 1); // kernel size = 3, stride = 1, padding = 1
    new InstanceNormalization(owned_inserting_layer_position, model_file, in_channel_counter, true);
    new ReLU(owned_inserting_layer_position);

    new Convolution(owned_inserting_layer_position, model_file, in_channel_counter, out_channel_number, 3, 1, 1); // kernel size = 3, stride = 1, padding = 1
    new InstanceNormalization(owned_inserting_layer_position, model_file, in_channel_counter, true);
    new ReLU(owned_inserting_layer_position);
    
    ++total_initialized_layer_amount;
}

Network::ResidualBlock::~ResidualBlock() {
    // free owned layers (base destructor `virtual`ed, can free derived)
    OperationLayer *now_layer = layers;
    while (now_layer != nullptr) {
        OperationLayer *next_layer = now_layer->next;
        delete now_layer;
        now_layer = next_layer;
    }
}

void Network::ResidualBlock::inference(Network *network) {

    // save results before inference
    int total_pixels_amount = network->feature_maps.width * network->feature_maps.height * network->feature_maps.amount;
    float *residual = static_cast<float *>(malloc(sizeof(float) *total_pixels_amount)); // not use `alloca` to prevent lacking of memory 
    if (residual == nullptr) {
        ErrorHandler::fatal_error("insufficient memory for residual inference!", __FILE__, __LINE__);
    }
    memcpy(residual, network->feature_maps.contents_front, total_pixels_amount * sizeof(float));

    // inference to 1 layer before end (to InstanceNormalization) 
    OperationLayer *now_layer = layers;
    while (now_layer->next != nullptr) {
        now_layer->inference(network);
        now_layer = now_layer->next;
    }

    // plus residual back
    for (int i = 0; i < total_pixels_amount; ++i) {
        network->feature_maps.contents_front[i] += residual[i]; 
    }
    DEBUG_PRINT(ResidualBlock::total_initialized_layer_amount, "%d plused");

    // do last inference (relu)
    now_layer->inference(network);

    // free!!
    free(residual);
    DEBUG_PRINT(ResidualBlock::total_initialized_layer_amount--, "%d");
}


int Network::ResidualBlock::total_initialized_layer_amount = 0;



// Segmentation fault!!
void Network::Upsampling::inference(Network *network) { // scaling = 2, YAGNI

    network->swap_feature_contents_buffers(); // using buffer for faster data arrangement

    // int all_total_pixels = network->feature_maps.width * network->feature_maps.height * network->feature_maps.amount;
    int out_width = network->feature_maps.width * 2;
    float *now_contents_front = network->feature_maps.contents_front;
    float *now_contents_back = network->feature_maps.contents_back;

    // every channel
    for (int channel_index = 0; channel_index < network->feature_maps.amount; ++channel_index) {
        // expand it
        for (int height_index = 0; height_index < network->feature_maps.height; ++height_index) {
            for (int width_index = 0; width_index < network->feature_maps.width; ++width_index) {
                // width, pixel * 2
                *now_contents_front = *now_contents_back;
                ++now_contents_front;
                *now_contents_front = *now_contents_back;
                ++now_contents_front;
            
                ++now_contents_back;
            }
            // height, pixel * 2
            memcpy(now_contents_front, now_contents_front - out_width, out_width * sizeof(float));
            now_contents_front += out_width;
        }   
    }

    // update feature map info
    network->feature_maps.width = out_width;
    network->feature_maps.height *= 2;

    DEBUG_PRINT(Upsampling::total_initialized_layer_amount--, "%d");
}

int Network::Upsampling::total_initialized_layer_amount = 0;