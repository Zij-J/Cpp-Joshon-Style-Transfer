#include "network.h"

#define INPUT_IMAGE "contents/3.jpg"
#define MODEL "models/mosaic.bin"
#define OUTPUT_IMAGE "outputs/3_stylized.png"


int main(void) {

    // load network(3 channel: RGB)
    Network net(3, MODEL);

    // open image
    net.input_image(INPUT_IMAGE);
    
    // image transform
    net.inference();
    
    // int halt;
    // cout << "enter something to continue..." << endl;
    // cin >> halt;
    

    // store image
    net.output_file_image(OUTPUT_IMAGE);
    
    return 0;
}