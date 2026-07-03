from armtune.system import _parse_arm_features, _parse_model

GRAVITON_CPUINFO = """processor\t: 0
BogoMIPS\t: 2100.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp sve i8mm bf16
CPU implementer\t: 0x41
CPU architecture: 8
CPU part\t: 0xd40
"""


def test_parse_arm_features_maps_kernel_names():
    feats = _parse_arm_features(GRAVITON_CPUINFO)
    assert "dotprod" in feats     # asimddp
    assert "i8mm" in feats
    assert "bf16" in feats
    assert "sve" in feats
    assert "neon" in feats        # asimd


def test_parse_model_falls_back_to_cpu_part():
    model = _parse_model(GRAVITON_CPUINFO, "aarch64")
    assert "0xd40" in model
