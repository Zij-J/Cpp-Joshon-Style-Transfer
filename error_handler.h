#ifndef ERROR_HANDLER_H
#define ERROR_HANDLER_H

#include <string>
using namespace std;


class ErrorHandler
{
public:
    static void fatal_error(string message, string file_name, int executed_line);
    static void warning(string message, string file_name, int executed_line);
    static void success_notice(string message, string file_name, int executed_line);
};


#endif