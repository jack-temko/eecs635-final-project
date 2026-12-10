idf_component_register(SRCS "main.c" "csi_common.c" "role_espnow.c" "chip_task.c" "chip_infer.c"
                       INCLUDE_DIRS ".")
# The nets' inner loops: -O2 (the project default is -Og debug)
set_source_files_properties(chip_infer.c PROPERTIES COMPILE_OPTIONS "-O2")
