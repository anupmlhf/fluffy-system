CXX ?= c++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wpedantic
VOSK_DIR ?= /usr/local
PORTAUDIO_PACKAGE ?= portaudio-2.0
PORTAUDIO_CFLAGS := $(shell pkg-config --cflags $(PORTAUDIO_PACKAGE) 2>/dev/null)
PORTAUDIO_LIBS := $(shell pkg-config --libs $(PORTAUDIO_PACKAGE) 2>/dev/null)

CPPFLAGS += -I$(VOSK_DIR)/include $(PORTAUDIO_CFLAGS)
LDFLAGS += -L$(VOSK_DIR)/lib -Wl,-rpath,$(abspath $(VOSK_DIR)/lib)
LDLIBS += -lvosk $(PORTAUDIO_LIBS)

TARGET := speech_to_text
SOURCE := speech_to_text.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SOURCE) $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -f $(TARGET)
