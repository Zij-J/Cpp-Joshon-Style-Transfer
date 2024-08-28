#include "network.h"

#define INPUT_IMAGE "contents/3.jpg"
#define MODEL "models/mosaic.model"
#define OUTPUT_IMAGE "outputs/3_stylized.png"


int main(void) {

    // load network(3 channel: RGB)
    Network net(3);

    // open image
    net.input_image(INPUT_IMAGE);
    
    // image transform
    net.inference();

    // store image
    net.output_file_image(OUTPUT_IMAGE);
    
    return 0;
}