from pathlib import Path


def _asset_path(path: str, base_dir: Path | None) -> str:
    """
    Paths in the index are relative to the processing output folder
    (e.g. "images/image_7.png") when base_dir is given, so the index stays
    valid wherever that folder lives.
    """
    path = Path(path)

    if base_dir is not None:
        return path.relative_to(base_dir).as_posix()

    return str(path)


def build_visual_asset_index(
    pages: list[dict],
    base_dir: Path | None = None
) -> list[dict]:
    """
    Build a page-aware index of all visual assets extracted from a PDF.

    Page renders preserve vector graphics and complete page layouts.
    Embedded images preserve original raster assets.
    """

    assets = []

    for page in pages:
        page_number = page["page_number"]

        rendered_image = page.get("rendered_image")

        if rendered_image:
            assets.append({
                "asset_id": f"page-{page_number:04d}-render",
                "page_number": page_number,
                "asset_type": "full_page_render",
                "visual_category": "unclassified",
                "path": _asset_path(rendered_image, base_dir),
                "width": page.get("rendered_image_width"),
                "height": page.get("rendered_image_height"),
                "description": None,
                "analysis_status": "pending"
            })

        for image_index, image in enumerate(
            page.get("images", []),
            start=1
        ):
            assets.append({
                "asset_id": (
                    f"page-{page_number:04d}-"
                    f"embedded-{image_index:03d}"
                ),
                "page_number": page_number,
                "asset_type": "embedded_image",
                "visual_category": "unclassified",
                "path": _asset_path(image["path"], base_dir),
                "width": image.get("width"),
                "height": image.get("height"),
                "extension": image.get("extension"),
                "xref": image.get("xref"),
                "description": None,
                "analysis_status": "pending"
            })

    return assets
