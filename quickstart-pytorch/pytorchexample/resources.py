"""Reference hardware profiles for heterogeneous federated learning clients.

Specifications describe real reference devices.
They are metadata only: they do not allocate or limit hardware resources.

Every value was checked against the sources listed in each profile's
"sources" field (verified on 2026-11-29). Fields that a source does not
state are None.
"""

CLIENT_PROFILES = {
    0: {
        "device": "Raspberry Pi 4 Model B",
        "cpu": {
            "architecture": "ARM Cortex-A72",
            "cores": 4,
            "frequency_ghz": 1.8,
        },
        "ram_gb": 4,  # Sold with 1, 2, 3, 4 or 8 GB LPDDR4
        "gpu": {
            "architecture": "VideoCore VI",
            "cuda": False,
            "cuda_cores": None,
            "tensor_cores": None,
            "ai_tops": None,
        },
        "network": {
            "ethernet_mbps": 1000,
            "wifi": "802.11ac",  # Dual-band 2.4/5.0 GHz 802.11b/g/n/ac
        },
        "notes": "Broadcom BCM2711 SoC.",
        "sources": [
            "Raspberry Pi Ltd, Raspberry Pi 4 Model B Product Brief: "
            "https://pip-assets.raspberrypi.com/categories/"
            "545-raspberry-pi-4-model-b/documents/"
            "RP-008344-DS-2-raspberry-pi-4-product-brief.pdf",
        ],
    },

    1: {
        "device": "Raspberry Pi 5",
        "cpu": {
            "architecture": "ARM Cortex-A76",
            "cores": 4,
            "frequency_ghz": 2.4,
        },
        "ram_gb": 8,
        "gpu": {
            "architecture": "VideoCore VII",
            "cuda": False,
            "cuda_cores": None,
            "tensor_cores": None,
            "ai_tops": None,
        },
        "network": {
            "ethernet_mbps": 1000,
            "wifi": "802.11ac",  # Dual-band, Infineon CYW43455
        },
        "notes": "Broadcom BCM2712 SoC.",
        "sources": [
            "Raspberry Pi Ltd, Introducing Raspberry Pi 5 (2023): "
            "https://www.raspberrypi.com/news/introducing-raspberry-pi-5/",
        ],
    },

    2: {
        "device": "NVIDIA Jetson Nano 4GB",
        "cpu": {
            "architecture": "ARM Cortex-A57",
            "cores": 4,
            "frequency_ghz": 1.43,
        },
        "ram_gb": 4,  # 4 GB 64-bit LPDDR4
        "gpu": {
            "architecture": "NVIDIA Maxwell",
            "cuda": True,
            "cuda_cores": 128,
            "tensor_cores": None,
            "ai_tops": None,  # NVIDIA states GFLOPS, not TOPS
            "ai_gflops_fp16": 472,
        },
        "network": {
            "ethernet_mbps": 1000,
            "wifi": None,  # M.2 Key-E slot only, no Wi-Fi card included
        },
        "notes": "GPU clock 921 MHz; 472 GFLOPS of FP16 compute.",
        "sources": [
            "NVIDIA Developer Blog, Jetson Nano Brings AI Computing to "
            "Everyone (2019): "
            "https://developer.nvidia.com/blog/jetson-nano-ai-computing/",
        ],
    },

    3: {
        "device": "NVIDIA Jetson Xavier NX 8GB",
        "cpu": {
            "architecture": "NVIDIA Carmel ARMv8.2",
            "cores": 6,
            "frequency_ghz": 1.9,  # Maximum clock, not all-core
        },
        "ram_gb": 8,  # 8 GB 128-bit LPDDR4x
        "gpu": {
            "architecture": "NVIDIA Volta",
            "cuda": True,
            "cuda_cores": 384,
            "tensor_cores": 48,
            "ai_tops": 21,  # INT8, at 15 W
        },
        "network": {
            "ethernet_mbps": 1000,
            "wifi": "802.11ac",  # Developer kit only; the module has none
        },
        "notes": (
            "1.9 GHz is the maximum CPU clock. 21 TOPS is INT8 at 15 W "
            "(14 TOPS at 10 W). Wi-Fi refers to the developer kit's "
            "pre-installed M.2 Key-E 2x2 802.11ac module."
        ),
        "sources": [
            "CNX Software, NVIDIA Jetson Xavier NX SoM (2019): "
            "https://www.cnx-software.com/2019/11/07/"
            "nvidia-jetson-xavier-nx-som-21-tops-ai-workloads/",
            "Hackster, Hands-On with the NVIDIA Jetson Xavier NX "
            "Developer Kit (2020): "
            "https://www.hackster.io/news/"
            "hands-on-with-the-nvidia-jetson-xavier-nx-developer-kit-"
            "fda389cbe7d2",
        ],
    },

    4: {
        "device": "NVIDIA Jetson Orin Nano Super 8GB",
        "cpu": {
            "architecture": "ARM Cortex-A78AE",
            "cores": 6,
            "frequency_ghz": 1.7,  # Super mode, up from 1.5 GHz
        },
        "ram_gb": 8,  # 8 GB 128-bit LPDDR5, 102 GB/s
        "gpu": {
            "architecture": "NVIDIA Ampere",
            "cuda": True,
            "cuda_cores": 1024,
            "tensor_cores": 32,
            "ai_tops": 67,  # INT8 sparse; 33 TOPS dense
        },
        "network": {
            "ethernet_mbps": 1000,
            "wifi": None,  # Not listed in NVIDIA's official specifications
        },
        "notes": (
            "67 TOPS is the sparse INT8 figure (33 TOPS dense). "
            "CPU frequency 1.7 GHz in Super mode."
        ),
        "sources": [
            "NVIDIA, Jetson Orin Nano Super Developer Kit: "
            "https://www.nvidia.com/en-us/autonomous-machines/"
            "embedded-systems/jetson-orin/nano-super-developer-kit/",
            "CNX Software, $249 NVIDIA Jetson Orin Nano Super Developer "
            "Kit (2024): "
            "https://cnx-software.com/2024/12/18/"
            "249-nvidia-jetson-orin-nano-super-developer-kit-targets-"
            "generative-ai-applications-at-the-edge/",
        ],
    },
}
