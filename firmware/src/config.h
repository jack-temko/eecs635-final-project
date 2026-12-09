// Shared settings for the transmitter (tx) and receiver (rx) boards.
// The tx and rx boards MUST be flashed with the same CSI_CHANNEL.
#pragma once

// 2.4 GHz channel (1-11 in the US). Every training session is channel 11: keep it. Channel 10 was
// tried (2026-12-08) and the CNN fell from 89% to 50% in the same room (palms cut short, "other"
// everywhere). Packet loss with a hand in the beam (up to 47%) came from a phone streaming video
// a foot from the rig: keep phones and laptops on Wi-Fi away from the boards. The receiver's
// "SCAN" command lists the traffic per channel.
#define CSI_CHANNEL        11

// Packets per second the transmitter sends = CSI samples per second at the receiver.
#define TX_RATE_HZ         200

// USB output format: binary frames by default; -DCSI_TEXT_OUTPUT=1 for the old hex lines.
#ifndef CSI_TEXT_OUTPUT
#define CSI_TEXT_OUTPUT    0
#endif

// Fixed transmit power in units of 0.25 dBm (52 = 13 dBm). Fixed so every session matches.
#define TX_POWER_QDBM      52

// Fixed PHY rate. MCS0 is the most robust 802.11n rate and carries an HT-LTF.
#define TX_PHY_RATE        WIFI_PHY_RATE_MCS0_LGI

// Channel width: always 40 MHz (128 HT-LTF slots, 114 carry signal; occupies CSI_CHANNEL
// plus the 20 MHz next to it). 20 MHz was dropped: its L-LTF CSI hid most of the motion.
#define CSI_BANDWIDTH_MHZ  40

// CSI from the 802.11n HT-LTF (384 bytes per packet at 40 MHz).
#define CSI_USE_HTLTF      1

// 40 MHz pairs the primary channel with the 20 MHz above or below it; pick the
// side that stays inside the 2.4 GHz band (channels 1-7 go up, 8-13 go down).
#define CSI_SECOND_CHAN    (CSI_CHANNEL <= 7 ? WIFI_SECOND_CHAN_ABOVE : WIFI_SECOND_CHAN_BELOW)

// Marker at the start of every transmitter payload, so the receiver ignores
// ESP-NOW traffic that isn't ours.
#define CSI_MAGIC          0x31495343u   // "CSI1" little-endian

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;      // increments by 1 per packet: gaps = lost packets
    uint32_t tx_us;    // transmitter clock, for checking timing jitter
} csi_tx_payload_t;
