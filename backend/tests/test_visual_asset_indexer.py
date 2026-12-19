from backend.modules.documents.processors.visual_asset_indexer import (
    build_visual_asset_index
)


def test_visual_index_includes_full_page_render():
    pages = [
        {
            "page_number": 1,
            "rendered_image": "pages/page_0001.png",
            "rendered_image_width": 1275,
            "rendered_image_height": 1650,
            "images": []
        }
    ]

    assets = build_visual_asset_index(pages)

    assert len(assets) == 1
    assert assets[0]["asset_id"] == "page-0001-render"
    assert assets[0]["asset_type"] == "full_page_render"
    assert assets[0]["page_number"] == 1
    assert assets[0]["width"] == 1275
    assert assets[0]["analysis_status"] == "pending"


def test_visual_index_includes_embedded_images():
    pages = [
        {
            "page_number": 3,
            "rendered_image": "pages/page_0003.png",
            "rendered_image_width": 1275,
            "rendered_image_height": 1650,
            "images": [
                {
                    "xref": 12,
                    "path": "images/image_12.png",
                    "width": 800,
                    "height": 600,
                    "extension": "png"
                }
            ]
        }
    ]

    assets = build_visual_asset_index(pages)

    assert len(assets) == 2

    embedded = assets[1]

    assert embedded["asset_id"] == "page-0003-embedded-001"
    assert embedded["asset_type"] == "embedded_image"
    assert embedded["page_number"] == 3
    assert embedded["xref"] == 12
    assert embedded["width"] == 800


def test_visual_index_handles_multiple_pages():
    pages = [
        {
            "page_number": 1,
            "rendered_image": "pages/page_0001.png",
            "images": []
        },
        {
            "page_number": 2,
            "rendered_image": "pages/page_0002.png",
            "images": []
        }
    ]

    assets = build_visual_asset_index(pages)

    assert len(assets) == 2
    assert assets[0]["page_number"] == 1
    assert assets[1]["page_number"] == 2
