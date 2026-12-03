// Shared settings for the transmitter (tx) and receiver (rx) boards.
// The tx and rx boards MUST be flashed with the same CSI_CHANNEL.
#pragma once

// 2.4 GHz channel (1-11 in the US). If a room is crowded, try 1, 6 or 11.
#define CSI_CHANNEL        11

// Packets per second the transmitter sends = CSI samples per second at the receiver.
// 100 matches the phone-hotspot recordings; the tools assume ~100.
#ifndef TX_RATE_HZ
#define TX_RATE_HZ         100   // packets per second (override with -DTX_RATE_HZ=200)
#endif

// USB output format: binary frames by default; -DCSI_TEXT_OUTPUT=1 for the old hex lines.
#ifndef CSI_TEXT_OUTPUT
#define CSI_TEXT_OUTPUT    0
#endif

// Fixed transmit power in units of 0.25 dBm (52 = 13 dBm). Fixed so every session matches.
#define TX_POWER_QDBM      52

// Fixed PHY rate. MCS0 is the most robust 802.11n rate and carries an HT-LTF.
#define TX_PHY_RATE        WIFI_PHY_RATE_MCS0_LGI

// Channel width: 20 or 40 MHz. Set per PlatformIO environment (tx_40mhz / rx_40mhz),
// so don't edit here. Both boards must use the same width.
//   20 MHz: 64 subcarrier slots, 52 (L-LTF) or 56 (HT-LTF) carry signal
//   40 MHz: 128 HT-LTF slots, 114 carry signal; occupies CSI_CHANNEL plus the
//           20 MHz next to it, so it overlaps more neighboring networks
#ifndef CSI_BANDWIDTH_MHZ
#define CSI_BANDWIDTH_MHZ  20
#endif

// Which training field the CSI comes from. 0 = legacy L-LTF only (matches all
// recordings so far, 128 bytes/packet). 1 = also capture the 802.11n HT-LTF
// (256 bytes at 20 MHz, 384 at 40 MHz). 40 MHz always needs it.
#ifndef CSI_USE_HTLTF
#define CSI_USE_HTLTF      (CSI_BANDWIDTH_MHZ == 40)
#endif

// 40 MHz pairs the primary channel with the 20 MHz above or below it; pick the
// side that stays inside the 2.4 GHz band (channels 1-7 go up, 8-13 go down).
#define CSI_SECOND_CHAN    (CSI_BANDWIDTH_MHZ == 40 \
                              ? (CSI_CHANNEL <= 7 ? WIFI_SECOND_CHAN_ABOVE : WIFI_SECOND_CHAN_BELOW) \
                              : WIFI_SECOND_CHAN_NONE)

#if CSI_BANDWIDTH_MHZ != 20 && CSI_BANDWIDTH_MHZ != 40
#error "CSI_BANDWIDTH_MHZ must be 20 or 40"
#endif

// Marker at the start of every transmitter payload, so the receiver ignores
// ESP-NOW traffic that isn't ours.
#define CSI_MAGIC          0x31495343u   // "CSI1" little-endian

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;      // increments by 1 per packet: gaps = lost packets
    uint32_t tx_us;    // transmitter clock, for checking timing jitter
} csi_tx_payload_t;
