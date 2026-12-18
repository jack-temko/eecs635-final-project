// ESP32-S3 Wi-Fi CSI firmware for the two-board rig. Two roles, picked by the
// PlatformIO environment (see platformio.ini):
//
//   tx   transmitter board
//   rx   receiver board (prints CSI over USB)

#include "csi_common.h"
#if CHIP_INFER
#include "chip_task.h"
#endif

#if (defined(CSI_ROLE_TX) + defined(CSI_ROLE_RX)) != 1
#error "Build with one of the PlatformIO environments: tx or rx"
#endif

void app_main(void)
{
    board_init();
#if defined(CSI_ROLE_TX)
    role_tx_espnow();            // never returns
#else
    csi_output_start();
#if CHIP_INFER
    chip_task_start();           // on-chip gesture recognition (build env rxchip)
#endif
    role_rx_espnow();            // never returns
#endif
}
