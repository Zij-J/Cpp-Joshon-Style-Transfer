# I'm using minGW (min-GNU for Windows): https://www.mingw-w64.org/
# It support make (originally called mingw32-make.exe under \bin) and g++


# Detect all .cpp, turn into .o format and define .exe name
SOURCES := $(wildcard *.cpp)
OUTS := $(addsuffix .o, $(basename $(SOURCES)))
DEPS := $(addsuffix .d, $(basename $(SOURCES)))
EXE := Joshon_Image_Transform

# compiler flags
FLAGS := -O -Wall # optimize a little 
DEBUG_FLAGS := -O0 -g -Wall # flags for GDB debug and turn on all warnings
RELEASE_FLAGS := -O2 # optimize lots! 


# cool beeping noise (ASCII: \007) worked on Windows cmd
# typed by Notepad++: Plugins > Converter > HEX -> ASCII, convert 07 to 
BEEP := 


# In Windows, command will differ. ps. Windows_NT: Windows New Technology architecture
ifeq ($(OS), Windows_NT)
	EXE := $(addsuffix .exe, $(EXE))
	CLEAR_COMMAND := del $(DEPS) $(OUTS) $(EXE)
else
	CLEAR_COMMAND := rm $(DEPS) $(OUTS) $(EXE)
endif


# First off, make all .o be depended(generated) and linked to form .EXE
# $@ means the target, $^ "all" dependencies, @ in front of a line surpress printing the line
$(EXE): $(OUTS)
	g++ $(FLAGS) -o $@ $^
	@echo $(BEEP)  

# Next, each .o will find its .cpp and be compiled seperately(not linked) if .cpp or HEADERS changed
# $< means the first of the dependecy list, -MMD generate dependency list(local included .h and .cpp) of .o files into .d files 
-include $(DEPS) # this include dependeny list of `.d`s. `-` means it ignore error of ".d files not found" in the first build
%.o: %.cpp
	g++ $(FLAGS) -MMD -o $@ -c $<


# debug build, make flags become DEBUG_FLAGS and trigger $(EXE) dependency
.PHONY: debug
debug: FLAGS := $(DEBUG_FLAGS)
debug: $(EXE)
	
# release build
.PHONY: release
release: FLAGS := $(RELEASE_FLAGS)
release: $(EXE)

# remove all .d, .o and .exe by `make clean`
.PHONY: clean
clean:
	$(CLEAR_COMMAND)
	@echo $(BEEP) 