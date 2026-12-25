"""Prepare the local OmniContact G1 collision asset used by the carrying task."""

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "omnicontact_sim2sim" / "g1_description")
    args = parser.parse_args()
    source = args.source / "g1_29dof.xml"
    target = ROOT / "data" / "g1_carry"
    xml = ET.parse(source)
    meshdir = Path(xml.find("compiler").get("meshdir", ""))
    for mesh in xml.findall("asset/mesh"):
        relative = meshdir / mesh.attrib["file"]
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.source / relative, dest)
    shutil.copy2(source, target / source.name)
    print(f"Prepared {target / source.name}")


if __name__ == "__main__":
    main()
