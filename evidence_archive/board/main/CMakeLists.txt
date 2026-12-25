idf_component_register(SRCS "model.c" INCLUDE_DIRS "." REQUIRES esp_timer spi_flash esp_system EMBED_FILES "packets.bin")
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -ffp-contract=off)
