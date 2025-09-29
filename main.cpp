#include "network.h"
#include "code_tester.h"

#define INPUT_IMAGE "contents/deadcell.jpg"
#define MODEL "models/mosaic.bin"
#define OUTPUT_IMAGE "outputs/deadcell_stylized.png"


int main(void) {

    // load network(3 channel: RGB)
    Network net(3, MODEL);

    // open image
    net.input_image(INPUT_IMAGE);
    
    // image transform
    profil_timer([&net](){ net.inference(); }, 1, false, __FILE__, __LINE__);
    // net.inference();
    

    // store image
    net.output_file_image(OUTPUT_IMAGE);
    
    return 0;
}