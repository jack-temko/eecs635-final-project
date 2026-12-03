// ESP32-S3 Wi-Fi CSI firmware. One codebase, three roles, picked by the
// PlatformIO environment (see platformio.ini):
//
//   tx          transmitter board for the two-board rig
//   rx          receiver board for the two-board rig  (prints CSI over USB)
//   rx_hotspot  receiver using a phone hotspot as the transmitter (original setup)

#include "csi_common.h"

#if (defined(CSI_ROLE_TX) + defined(CSI_ROLE_RX) + defined(CSI_ROLE_RX_HOTSPOT)) != 1
#error "Build with exactly one of the PlatformIO environments: tx, rx, rx_hotspot"
#endif

void app_main(void)
{
    board_init();
#if defined(CSI_ROLE_TX)
    role_tx_espnow();            // never returns
#else
    csi_output_start();
  #if defined(CSI_ROLE_RX)
    role_rx_espnow();            // never returns
  #else
    role_rx_hotspot();
    csi_monitor_loop();
  #endif
#endif
}
