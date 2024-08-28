// seperate definition to speed up compile time

#define STB_IMAGE_IMPLEMENTATION        // allow "thirdparty/stb/stb_image.h" be defined at here 
#define STB_IMAGE_WRITE_IMPLEMENTATION  // allow "thirdparty/stb/stb_image_write.h" be defined at here 

#define STBI_ONLY_JPEG  // only jpg & png needed, reduce `stb_image` binary size
#define STBI_ONLY_PNG


#include "thirdparty/stb/stb_image.h"       // ~34 KB
#include "thirdparty/stb/stb_image_write.h" // ~68 KB (algorithms included, must be big)