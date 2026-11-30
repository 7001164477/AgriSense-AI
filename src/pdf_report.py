"""ReportLab PDF generation for SmartAgri AI plant disease analysis reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def generate_analysis_pdf(
    record: dict[str, Any],
    output_pdf_path: str | Path,
    upload_folder: str | Path,
    processed_folder: str | Path,
) -> Path:
    """Create a structured PDF report for a single saved leaf analysis record."""
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"SmartAgri AI Report #{record['analysis_id']}",
    )

    styles = getSampleStyleSheet()
    forest = colors.HexColor("#143D27")
    emerald = colors.HexColor("#1F7A4C")
    mint_bg = colors.HexColor("#EEF7F1")
    border_col = colors.HexColor("#C9DFD0")

    title_style = ParagraphStyle(
        "SmartTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.white,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "SmartSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#D1FAE5"),
    )
    section_style = ParagraphStyle(
        "SectionHead",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=forest,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1F2937"),
    )

    story: list[Any] = []

    # Header banner
    header_table = Table(
        [
            [
                Paragraph("SmartAgri AI — Leaf Disease Analysis Report", title_style),
            ],
            [
                Paragraph(
                    f"Record ID: #{record['analysis_id']}  |  "
                    f"Analysis Date: {record['analysis_date'][:19].replace('T', ' ')} UTC",
                    subtitle_style,
                ),
            ],
        ],
        colWidths=[178 * mm],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), forest),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (0, 0), 10),
                ("BOTTOMPADDING", (0, 1), (0, 1), 10),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 8))

    # User & Plant Information
    story.append(Paragraph("1. User & Plant Information", section_style))
    info_rows = [
        ["User Name", record["user_name"], "Location / Region", record["location"]],
        ["State", record["state"], "Selected Plant", record["plant_type"]],
        ["Growth Stage", record["growth_stage"], "Reported Condition", record["plant_condition"]],
    ]
    if record.get("additional_observations"):
        info_rows.append(
            ["Observations", Paragraph(record["additional_observations"], body_style), "", ""]
        )

    info_table = Table(info_rows, colWidths=[34 * mm, 55 * mm, 36 * mm, 53 * mm])
    info_style = [
        ("BACKGROUND", (0, 0), (0, -1), mint_bg),
        ("BACKGROUND", (2, 0), (2, -1), mint_bg),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#111827")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, border_col),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]
    if record.get("additional_observations"):
        info_style.append(("SPAN", (1, -1), (3, -1)))
    info_table.setStyle(TableStyle(info_style))
    story.append(info_table)

    # Prediction Summary
    story.append(Paragraph("2. Machine Learning Prediction Summary", section_style))
    conf_pct = f"{float(record['confidence_score']) * 100:.2f}%"
    pred_table = Table(
        [
            ["Predicted Plant", "Predicted Disease / Class", "Status", "Model Confidence"],
            [
                record["predicted_plant"],
                Paragraph(record["predicted_disease"], body_style),
                record["prediction_status"],
                conf_pct,
            ],
        ],
        colWidths=[36 * mm, 76 * mm, 33 * mm, 33 * mm],
    )
    pred_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), emerald),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("ALIGN", (2, 1), (3, 1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(pred_table)

    if record.get("warning_message"):
        story.append(Spacer(1, 5))
        story.append(
            Paragraph(f"<b>Advisory Note:</b> {record['warning_message']}", body_style)
        )

    # Visual Image Comparison
    story.append(Paragraph("3. Leaf Image Processing & Segmentation", section_style))
    orig_path = Path(upload_folder) / record["image_filename"]
    proc_path = Path(processed_folder) / record.get("processed_filename", "")
    seg_path = Path(processed_folder) / record.get("segmented_filename", "")

    img_cells = []
    caption_cells = []
    for label, path in [
        ("Uploaded Original", orig_path),
        ("Processed Leaf Mask", proc_path),
        ("Color Segmentation", seg_path),
    ]:
        if path.exists() and path.is_file():
            img_cells.append(RLImage(str(path), width=52 * mm, height=52 * mm))
        else:
            img_cells.append(Paragraph("Image unavailable", body_style))
        caption_cells.append(Paragraph(f"<b>{label}</b>", body_style))

    img_table = Table([img_cells, caption_cells], colWidths=[59 * mm, 59 * mm, 59 * mm])
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, border_col),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_col),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(img_table)

    # Extracted Image Features
    story.append(Paragraph("4. Extracted Computer Vision & Texture Features", section_style))
    feats = record.get("features", {})
    feat_rows = [
        ["Color Segmentation & Mean RGB/HSV", "Value", "Texture (GLCM) & Shape", "Value"],
        [
            "Green Region (%)",
            f"{feats.get('green_pct', record['green_pct']):.2f}%",
            "GLCM Contrast",
            f"{feats.get('glcm_contrast', 0.0):.4f}",
        ],
        [
            "Yellow Region (%)",
            f"{feats.get('yellow_pct', record['yellow_pct']):.2f}%",
            "GLCM Homogeneity",
            f"{feats.get('glcm_homogeneity', 0.0):.4f}",
        ],
        [
            "Brown Region (%)",
            f"{feats.get('brown_pct', record['brown_pct']):.2f}%",
            "GLCM Energy",
            f"{feats.get('glcm_energy', 0.0):.4f}",
        ],
        [
            "Mean RGB",
            f"({feats.get('mean_r', 0):.1f}, {feats.get('mean_g', 0):.1f}, {feats.get('mean_b', 0):.1f})",
            "GLCM Correlation",
            f"{feats.get('glcm_correlation', 0.0):.4f}",
        ],
        [
            "Mean HSV",
            f"({feats.get('mean_h', 0):.1f}, {feats.get('mean_s', 0):.1f}, {feats.get('mean_v', 0):.1f})",
            "Leaf Area / Perimeter",
            f"{feats.get('leaf_area', 0):.0f} px / {feats.get('leaf_perimeter', 0):.1f} px",
        ],
        [
            "Contour Area",
            f"{feats.get('contour_area', 0):.1f} px²",
            "Aspect Ratio",
            f"{feats.get('aspect_ratio', 0):.3f}",
        ],
    ]
    feat_table = Table(feat_rows, colWidths=[52 * mm, 37 * mm, 52 * mm, 37 * mm])
    feat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), mint_bg),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(feat_table)

    # Agricultural Recommendations
    story.append(Paragraph("5. Educational Recommendations & Crop Care", section_style))
    recs = record.get("recommendations", {})
    if recs.get("overview"):
        story.append(Paragraph(f"<b>Overview:</b> {recs['overview']}", body_style))
        story.append(Spacer(1, 4))

    for label, key in [
        ("Common Symptoms", "symptoms"),
        ("Preventive Measures", "preventive_measures"),
        ("General Crop Care", "care_suggestions"),
    ]:
        items = recs.get(key) or []
        if items:
            bullets = "<br/>".join(f"• {item}" for item in items)
            story.append(Paragraph(f"<b>{label}:</b><br/>{bullets}", body_style))
            story.append(Spacer(1, 4))

    story.append(
        Paragraph(
            f"<i>{recs.get('expert_notice', 'Consult a certified agricultural expert to confirm any diagnosis.')}</i>",
            body_style,
        )
    )

    doc.build(story)
    return out_path
