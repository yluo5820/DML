"""Attach the Can replay to the marked slide picture without rebuilding the deck."""
import argparse
import hashlib
import os
import posixpath
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree as ET


NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "p14": "http://schemas.microsoft.com/office/powerpoint/2010/main",
    "q": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
}
MEDIA = "ppt/media/can-replay.mp4"
EXT_URI = "{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}"


def tag(prefix, name):
    return ET.QName(NS[prefix], name)


def part_for_slide(package, number):
    presentation = ET.fromstring(package.read("ppt/presentation.xml"))
    slides = presentation.findall("p:sldIdLst/p:sldId", NS)
    if not 1 <= number <= len(slides):
        raise ValueError(f"Slide {number} is outside this deck's {len(slides)} slides")
    rid = slides[number - 1].get(tag("r", "id"))
    rels = ET.fromstring(package.read("ppt/_rels/presentation.xml.rels"))
    target = rels.xpath("q:Relationship[@Id=$rid]/@Target", namespaces=NS, rid=rid)[0]
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join("ppt", target))


def attach_media_timing(slide, shape_id):
    timing = slide.find("p:timing", NS)
    if timing is None:
        timing = ET.Element(tag("p", "timing"))
        trailing = slide.find("p:extLst", NS)
        slide.insert(slide.index(trailing) if trailing is not None else len(slide), timing)
    ids = [int(value) for value in timing.xpath(".//p:cTn/@id", namespaces=NS)]
    new_id = max(ids, default=0) + 1
    nodes = timing.find("p:tnLst", NS)
    if nodes is None:
        nodes = ET.Element(tag("p", "tnLst"))
        timing.insert(0, nodes)
    roots = nodes.xpath("p:par/p:cTn[@nodeType='tmRoot']", namespaces=NS)
    if roots:
        root = roots[0]
    elif len(nodes):
        raise ValueError("Existing slide timing has no standard root; refusing to replace it")
    else:
        root = ET.SubElement(ET.SubElement(nodes, tag("p", "par")), tag("p", "cTn"),
                             id=str(new_id), dur="indefinite", restart="never", nodeType="tmRoot")
        new_id += 1
    children = root.find("p:childTnLst", NS)
    if children is None:
        children = ET.Element(tag("p", "childTnLst"))
        subnodes = root.find("p:subTnLst", NS)
        root.insert(root.index(subnodes) if subnodes is not None else len(root), children)
    video = ET.SubElement(children, tag("p", "video"), fullScrn="1")
    common = ET.SubElement(video, tag("p", "cMediaNode"), vol="80000")
    time_node = ET.SubElement(common, tag("p", "cTn"), id=str(new_id), fill="hold", display="0")
    conditions = ET.SubElement(time_node, tag("p", "stCondLst"))
    ET.SubElement(conditions, tag("p", "cond"), delay="indefinite")
    target = ET.SubElement(common, tag("p", "tgtEl"))
    ET.SubElement(target, tag("p", "spTgt"), spid=shape_id)


def attach_to_picture(package, slide, rels, slide_path, marker, poster):
    matches = slide.xpath(".//p:pic/p:nvPicPr/p:cNvPr[@name=$marker or @descr=$marker]",
                          namespaces=NS, marker=marker)
    if not matches and poster is not None:
        digest = hashlib.sha256(poster.read_bytes()).digest()
        targets = {item.get("Id"): item for item in rels}
        for pic in slide.findall(".//p:pic", NS):
            blip = pic.find("p:blipFill/a:blip", NS)
            if blip is None:
                continue
            rel = targets.get(blip.get(tag("r", "embed")))
            if rel is None or rel.get("TargetMode") == "External":
                continue
            target = rel.get("Target")
            image = target.lstrip("/") if target.startswith("/") else posixpath.normpath(
                posixpath.join(posixpath.dirname(slide_path), target))
            if hashlib.sha256(package.read(image)).digest() == digest:
                matches.append(pic.find("p:nvPicPr/p:cNvPr", NS))
    if len(matches) != 1:
        raise ValueError(f"Expected one picture marked {marker!r}, found {len(matches)}")
    properties = matches[0]
    if not properties.get("name"):
        properties.set("name", marker)
    if not properties.get("descr"):
        properties.set("descr", "Outcome-selected Can replay. Click to play the two branches full screen.")
    nv = properties.getparent().find("p:nvPr", NS)
    if nv is None:
        nv = ET.SubElement(properties.getparent(), tag("p", "nvPr"))
    if nv.find("a:videoFile", NS) is not None or properties.find("a:hlinkClick", NS) is not None:
        raise ValueError("The marker already has media or a click action")
    used_ids = {relationship.get("Id") for relationship in rels}

    def add_rel(kind):
        index = 1
        while f"rId{index}" in used_ids:
            index += 1
        rid = f"rId{index}"
        used_ids.add(rid)
        ET.SubElement(rels, tag("q", "Relationship"), Id=rid, Type=kind,
                      Target=posixpath.relpath(MEDIA, posixpath.dirname(slide_path)))
        return rid

    video_rid = add_rel(NS["r"] + "/video")
    media_rid = add_rel("http://schemas.microsoft.com/office/2007/relationships/media")
    click = ET.Element(tag("a", "hlinkClick"), action="ppaction://media")
    properties.insert(0, click)
    legacy = ET.Element(tag("a", "videoFile"))
    legacy.set(tag("r", "link"), video_rid)
    extensions = nv.find("p:extLst", NS)
    anchor = nv.xpath("p:custDataLst|p:extLst", namespaces=NS)
    nv.insert(nv.index(anchor[0]) if anchor else len(nv), legacy)
    if extensions is None:
        extensions = ET.SubElement(nv, tag("p", "extLst"))
    extension = ET.SubElement(extensions, tag("p", "ext"), uri=EXT_URI)
    modern = ET.SubElement(extension, tag("p14", "media"), nsmap={"p14": NS["p14"]})
    modern.set(tag("r", "embed"), media_rid)
    attach_media_timing(slide, properties.get("id"))


def patch(source, output, video, slide_number, marker, poster):
    with ZipFile(source) as package:
        slide_path = part_for_slide(package, slide_number)
        directory, name = posixpath.split(slide_path)
        rels_path = posixpath.join(directory, "_rels", name + ".rels")
        slide = ET.fromstring(package.read(slide_path))
        rels = ET.fromstring(package.read(rels_path))
        types = ET.fromstring(package.read("[Content_Types].xml"))
        if MEDIA in package.namelist():
            raise ValueError(f"The package already contains {MEDIA}")
        attach_to_picture(package, slide, rels, slide_path, marker, poster)
        existing_type = types.xpath("ct:Default[translate(@Extension,'MP','mp')='mp4']/@ContentType",
                                    namespaces=NS)
        if not existing_type:
            types.insert(0, ET.Element(tag("ct", "Default"), Extension="mp4", ContentType="video/mp4"))
        elif existing_type != ["video/mp4"]:
            ET.SubElement(types, tag("ct", "Override"), PartName="/" + MEDIA, ContentType="video/mp4")
        replacements = {
            path: ET.tostring(tree, encoding="UTF-8", xml_declaration=True, standalone=True)
            for path, tree in [(slide_path, slide), (rels_path, rels), ("[Content_Types].xml", types)]
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".pptx", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            with ZipFile(temporary, "w") as result:
                result.comment = package.comment
                for info in package.infolist():
                    data = replacements[info.filename] if info.filename in replacements else package.read(info)
                    result.writestr(info, data)
                result.write(video, MEDIA, compress_type=ZIP_DEFLATED)
            with ZipFile(temporary) as result:
                if result.testzip() is not None or result.read(MEDIA) != video.read_bytes():
                    raise RuntimeError("Embedded media did not pass ZIP or byte verification")
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="deck containing the marked poster picture")
    parser.add_argument("output", type=Path, help="destination deck")
    parser.add_argument("--video", type=Path, default=Path(__file__).parent / "media/can-replay.mp4")
    parser.add_argument("--poster", type=Path, default=Path(__file__).parent / "media/can-poster.png",
                        help="exact PNG for unique match if the authoring tool dropped the marker")
    parser.add_argument("--slide", type=int, default=5)
    parser.add_argument("--marker", default="can-replay-poster")
    args = parser.parse_args()
    patch(args.source, args.output, args.video, args.slide, args.marker, args.poster)
