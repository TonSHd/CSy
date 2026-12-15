CSY_DIR := src
VERSION := $(strip $(shell cat VERSION))
PREFIX ?= /usr
DESTDIR ?=
CXX := g++
NVCC ?= nvcc
CXXFLAGS := -std=c++17 -O3 -Wall -Wno-unused-parameter -Wno-unused-variable -MMD -MP -pthread
LDFLAGS := -ldl -pthread -static-libstdc++ -static-libgcc

ifneq ($(shell pkg-config --exists gmpxx 2>/dev/null && echo yes),)
CXXFLAGS += -DCSY_WITH_GMP=1 $(shell pkg-config --cflags gmpxx)
LDFLAGS += $(shell pkg-config --libs gmpxx)
endif

SOURCES := \
	$(CSY_DIR)/resource.cpp \
	$(CSY_DIR)/ccm.cpp \
	$(CSY_DIR)/osinfo.cpp \
	$(CSY_DIR)/lexer.cpp \
	$(CSY_DIR)/ast_printer.cpp \
	$(CSY_DIR)/parser.cpp \
	$(CSY_DIR)/project.cpp \
	$(CSY_DIR)/object_file.cpp \
	$(CSY_DIR)/linker.cpp \
	$(CSY_DIR)/explain.cpp \
	$(CSY_DIR)/diagnostic.cpp \
	$(CSY_DIR)/voice.cpp \
	$(CSY_DIR)/suggest.cpp \
	$(CSY_DIR)/semantic.cpp \
	$(CSY_DIR)/codegen.cpp \
	$(CSY_DIR)/ir.cpp \
	$(CSY_DIR)/value.cpp \
	$(CSY_DIR)/builtins_ext.cpp \
	$(CSY_DIR)/builtin_arity.cpp \
	$(CSY_DIR)/sha256.cpp \
	$(CSY_DIR)/builtins_std.cpp \
	$(CSY_DIR)/builtins_general.cpp \
	$(CSY_DIR)/builtins_lang.cpp \
	$(CSY_DIR)/regex_engine.cpp \
	$(CSY_DIR)/builtins_data.cpp \
	$(CSY_DIR)/call_args.cpp \
	$(CSY_DIR)/process.cpp \
	$(CSY_DIR)/compress.cpp \
	$(CSY_DIR)/zstd.cpp \
	$(CSY_DIR)/json.cpp \
	$(CSY_DIR)/parquet.cpp \
	$(CSY_DIR)/csv.cpp \
	$(CSY_DIR)/dataset.cpp \
	$(CSY_DIR)/ai_tensor.cpp \
	$(CSY_DIR)/ai_data.cpp \
	$(CSY_DIR)/ai_layers.cpp \
	$(CSY_DIR)/ai_layers_api.cpp \
	$(CSY_DIR)/ai_lm_layers.cpp \
	$(CSY_DIR)/ai_fusion.cpp \
	$(CSY_DIR)/ai_interop.cpp \
	$(CSY_DIR)/media_image.cpp \
	$(CSY_DIR)/media_jpeg.cpp \
	$(CSY_DIR)/media_audio.cpp \
	$(CSY_DIR)/media_video.cpp \
	$(CSY_DIR)/ai_media_api.cpp \
	$(CSY_DIR)/ai_lm_api.cpp \
	$(CSY_DIR)/ai_ml_common.cpp \
	$(CSY_DIR)/ai_ml_metrics.cpp \
	$(CSY_DIR)/ai_ml_linear.cpp \
	$(CSY_DIR)/ai_ml_neighbors.cpp \
	$(CSY_DIR)/ai_ml_trees.cpp \
	$(CSY_DIR)/ai_ml_cluster.cpp \
	$(CSY_DIR)/ai_ml_api.cpp \
	$(CSY_DIR)/ai_ops.cpp \
	$(CSY_DIR)/ai_gemm.cpp \
	$(CSY_DIR)/ai_gen_x64.cpp \
	$(CSY_DIR)/ai_vec.cpp \
	$(CSY_DIR)/ai_graph.cpp \
	$(CSY_DIR)/ai_graph_api.cpp \
	$(CSY_DIR)/llm_tensors.cpp \
	$(CSY_DIR)/llm_config.cpp \
	$(CSY_DIR)/llm_tokenizer.cpp \
	$(CSY_DIR)/llm_model.cpp \
	$(CSY_DIR)/llm_api.cpp \
	$(CSY_DIR)/llm_quant.cpp \
	$(CSY_DIR)/llm_qfile.cpp \
	$(CSY_DIR)/llm_gpu.cpp \
	$(CSY_DIR)/llm_cuda.cpp \
	$(CSY_DIR)/llm_gpu_emu.cpp \
	$(CSY_DIR)/ai_pool.cpp \
	$(CSY_DIR)/ai_tune.cpp \
	$(CSY_DIR)/pi.cpp \
	$(CSY_DIR)/gpu_nvidia.cpp \
	$(CSY_DIR)/native_cache.cpp \
	$(CSY_DIR)/native_jit.cpp \
	$(CSY_DIR)/native_aot.cpp \
	$(CSY_DIR)/tui.cpp \
	$(CSY_DIR)/vm.cpp \
	$(CSY_DIR)/main.cpp

OBJECTS := $(SOURCES:.cpp=.o)

csyc: $(OBJECTS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJECTS) $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -I$(CSY_DIR) -c $< -o $@

$(CSY_DIR)/main.o: VERSION
$(CSY_DIR)/main.o: CXXFLAGS += -DCSYC_VERSION='"$(VERSION)"'

$(CSY_DIR)/vm.o: CXXFLAGS += -O2

-include $(OBJECTS:.o=.d)

clean:
	rm -f $(OBJECTS) $(OBJECTS:.o=.d) csyc

BINDIR := $(DESTDIR)$(PREFIX)/bin
MANDIR := $(DESTDIR)$(PREFIX)/share/man/man1
DOCDIR := $(DESTDIR)$(PREFIX)/share/doc/csyc
DATADIR := $(DESTDIR)$(PREFIX)/share/csyc

install: csyc
	install -d "$(BINDIR)" "$(MANDIR)" "$(DATADIR)" "$(DOCDIR)/ccm"
	install -s -m 0755 csyc "$(BINDIR)/csyc"
	gzip -9n < packaging/csyc.1 > "$(MANDIR)/csyc.1.gz" && chmod 0644 "$(MANDIR)/csyc.1.gz"
	install -m 0644 README.md "$(DOCDIR)/"
	install -m 0755 scripts/ccm_tools.py "$(DOCDIR)/ccm/"
	install -m 0644 ccm_table.bin "$(DATADIR)/ccm_table.bin"

uninstall:
	rm -f "$(BINDIR)/csyc" "$(MANDIR)/csyc.1.gz"
	rm -rf "$(DOCDIR)" "$(DATADIR)"

check: csyc
	CSYC="$(CURDIR)/csyc" bash scripts/check.sh

.PHONY: check clean cuda install uninstall

CSY_DATA_HOME := $(if $(XDG_DATA_HOME),$(XDG_DATA_HOME),$(HOME)/.local/share)
CUDA_PLUGIN_DIR ?= $(CSY_DATA_HOME)/csyc/lib

cuda: csyc src/ai_cuda_kernels.cu src/ai_cuda_runtime.cu src/ai_cuda_layers.cuh
	@mkdir -p third_party/csy_ai_cuda
	$(NVCC) -O3 -std=c++17 -Xcompiler=-fPIC -shared src/ai_cuda_kernels.cu src/ai_cuda_runtime.cu -lcublas -o third_party/csy_ai_cuda/libcsy_ai_cuda.so
	install -d -m 0700 $(CUDA_PLUGIN_DIR)
	install -m 0755 third_party/csy_ai_cuda/libcsy_ai_cuda.so $(CUDA_PLUGIN_DIR)/libcsy_ai_cuda.so
	@echo "CUDA plugin installed to $(CUDA_PLUGIN_DIR)/libcsy_ai_cuda.so"
