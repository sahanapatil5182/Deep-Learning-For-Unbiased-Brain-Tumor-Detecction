import os
import io
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from config import Config

def generate_clinical_pdf_report(analysis, user=None) -> io.BytesIO:
    """
    Generate a high-resolution, multi-page clinical PDF report using ReportLab.
    Embeds patient/clinician info, diagnostic KPIs, scan visualizations,
    model benchmark specifications, and clinical cautions.
    Supports:
    - MRI 4-Class Classification (Grad-CAM)
    - MRI Tumor Boundary Segmentation (BRISC2025 U-Net)
    - CT Binary Classification (EfficientNet-B0)
    - PET 3D Uptake Segmentation (nnU-Net v2 5-Fold Ensemble)
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    
    # Custom Brand Typography
    primary_color = colors.HexColor("#0284c7")
    navy_dark = colors.HexColor("#0f172a")
    text_muted = colors.HexColor("#64748b")
    bg_subtle = colors.HexColor("#f8fafc")
    border_color = colors.HexColor("#e2e8f0")
    danger_color = colors.HexColor("#ef4444")
    success_color = colors.HexColor("#10b981")

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=navy_dark,
        spaceAfter=2
    )
    
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=primary_color,
        spaceAfter=10
    )

    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=navy_dark,
        spaceBefore=8,
        spaceAfter=4
    )

    meta_label = ParagraphStyle(
        "MetaLabel",
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=text_muted
    )

    meta_value = ParagraphStyle(
        "MetaValue",
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=navy_dark
    )

    body_text = ParagraphStyle(
        "BodyText",
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=navy_dark
    )

    caution_text = ParagraphStyle(
        "CautionText",
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#475569")
    )

    story = []

    # 1. Header Banner Table
    if isinstance(user, dict):
        username_str = user.get("username", analysis.username or "demo_doctor")
        user_fullname = user.get("full_name", "Dr. Clinician")
        user_role = user.get("role", "Neuro-Oncologist / Researcher")
        user_inst = user.get("institution", "Medical Imaging AI Center")
        uid_val = user.get('id', 1)
        user_id_str = f"UID-{uid_val:04d}" if isinstance(uid_val, int) else "UID-0001"
    elif hasattr(user, "username"):
        username_str = user.username or analysis.username or "demo_doctor"
        user_fullname = getattr(user, "full_name", "Dr. Clinician") or "Dr. Clinician"
        user_role = getattr(user, "role", "Neuro-Oncologist / Researcher") or "Neuro-Oncologist / Researcher"
        user_inst = getattr(user, "institution", "Medical Imaging AI Center") or "Medical Imaging AI Center"
        uid_val = getattr(user, 'id', 1)
        user_id_str = f"UID-{uid_val:04d}" if isinstance(uid_val, int) else "UID-0001"
    elif isinstance(user, str):
        username_str = user
        user_fullname = "Dr. Clinician"
        user_role = "Neuro-Oncologist / Researcher"
        user_inst = "Medical Imaging AI Center"
        user_id_str = "UID-0001"
    else:
        username_str = analysis.username or "demo_doctor"
        user_fullname = "Dr. Clinician"
        user_role = "Neuro-Oncologist / Researcher"
        user_inst = "Medical Imaging AI Center"
        user_id_str = "UID-0001"

    is_mri_seg = (analysis.modality == "MRI" and bool(analysis.mask_path))

    header_data = [
        [
            Paragraph("<b>Brain Tumor AI &mdash; Multimodal Analysis</b>", title_style),
            Paragraph(f"<b>Report ID:</b> {analysis.analysis_id}<br/><b>Date:</b> {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", ParagraphStyle("HeaderRight", fontName="Helvetica", fontSize=8.5, leading=11, alignment=2, textColor=text_muted))
        ],
        [
            Paragraph("Clinical Decision-Support & Diagnostic Neuro-Imaging Summary", subtitle_style),
            Paragraph(f"<b>Modality:</b> {analysis.modality} Scan ({'Segmentation' if is_mri_seg else ('Classification' if analysis.modality == 'MRI' else 'Analysis')})", ParagraphStyle("ModalityRight", fontName="Helvetica-Bold", fontSize=9, alignment=2, textColor=primary_color))
        ]
    ]

    header_table = Table(header_data, colWidths=[3.8 * inch, 3.4 * inch])
    header_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(header_table)
    story.append(HRFlowable(width="100%", thickness=1.5, color=primary_color, spaceBefore=4, spaceAfter=8))

    # 2. Patient / Clinician Information Grid
    clinician_info_data = [
        [
            Paragraph("<b>Clinician / Investigator:</b>", meta_label),
            Paragraph(f"{user_fullname} ({username_str})", meta_value),
            Paragraph("<b>User / Provider ID:</b>", meta_label),
            Paragraph(user_id_str, meta_value)
        ],
        [
            Paragraph("<b>Department / Role:</b>", meta_label),
            Paragraph(user_role, meta_value),
            Paragraph("<b>Institution:</b>", meta_label),
            Paragraph(user_inst, meta_value)
        ],
        [
            Paragraph("<b>Source File:</b>", meta_label),
            Paragraph(str(analysis.filename)[:40], meta_value),
            Paragraph("<b>Inference Time:</b>", meta_label),
            Paragraph(f"{analysis.inference_time:.3f} seconds", meta_value)
        ]
    ]

    clinician_table = Table(clinician_info_data, colWidths=[1.8 * inch, 2.0 * inch, 1.6 * inch, 1.8 * inch])
    clinician_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg_subtle),
        ("BOX", (0, 0), (-1, -1), 1, border_color),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(clinician_table)
    story.append(Spacer(1, 10))

    # 3. Primary AI Diagnostic Findings
    story.append(Paragraph("Diagnostic AI Findings & Radiological Evaluation", section_heading))
    
    pred_lower = analysis.prediction.lower()
    is_positive = any(w in pred_lower for w in ["tumor", "detected", "positive", "gtv", "glioma", "meningioma", "pituitary"]) and not ("no tumor" in pred_lower)
    pred_color = danger_color if is_positive else success_color
    
    if analysis.confidence is not None:
        conf_val = analysis.confidence if analysis.confidence > 1 else (analysis.confidence * 100)
        conf_str = f"{conf_val:.2f}%"
    else:
        conf_str = "N/A"
    
    meta_dict = analysis.extra_metadata or {}
    spatial_metrics = meta_dict.get("spatial_metrics", {})
    vol_cm3 = meta_dict.get("tumor_volume_cm3", meta_dict.get("tumor_volume", "N/A"))
    voxels = meta_dict.get("tumor_voxels", meta_dict.get("tumor_pixels", "N/A"))
    dimensions = meta_dict.get("dimensions", "N/A")

    if is_mri_seg:
        area_mm2 = spatial_metrics.get("estimated_area_mm2", "N/A")
        area_pct = spatial_metrics.get("tumor_area_percentage", "N/A")
        kpi_data = [
            [
                Paragraph("<b>Primary AI Prediction</b>", meta_label),
                Paragraph("<b>Confidence</b>", meta_label),
                Paragraph("<b>Estimated Tumor Area</b>", meta_label),
                Paragraph("<b>Brain Area Coverage</b>", meta_label)
            ],
            [
                Paragraph(f"<b><font color='{pred_color.hexval()}'>{analysis.prediction}</font></b>", ParagraphStyle("KPI1", fontName="Helvetica-Bold", fontSize=10, leading=13)),
                Paragraph(f"<b>{conf_str}</b>", ParagraphStyle("KPI2", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=navy_dark)),
                Paragraph(f"<b>{area_mm2} mm&sup2;</b>" if area_mm2 != 'N/A' else "N/A", ParagraphStyle("KPI3", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=navy_dark)),
                Paragraph(f"<b>{area_pct}%</b>" if area_pct != 'N/A' else "N/A", ParagraphStyle("KPI4", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=navy_dark))
            ]
        ]
    elif analysis.modality == "MRI":
        kpi_data = [
            [
                Paragraph("<b>Primary AI Prediction</b>", meta_label),
                Paragraph("<b>Confidence</b>", meta_label),
                Paragraph("<b>Analysis Type</b>", meta_label),
                Paragraph("<b>Explainability</b>", meta_label)
            ],
            [
                Paragraph(f"<b><font color='{pred_color.hexval()}'>{analysis.prediction}</font></b>", ParagraphStyle("KPI1", fontName="Helvetica-Bold", fontSize=10, leading=13)),
                Paragraph(f"<b>{conf_str}</b>", ParagraphStyle("KPI2", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=navy_dark)),
                Paragraph("<b>4-Class Classification</b>", ParagraphStyle("KPI3", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=navy_dark)),
                Paragraph("<b>Grad-CAM (top_conv)</b>", ParagraphStyle("KPI4", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=navy_dark))
            ]
        ]
    else:
        kpi_data = [
            [
                Paragraph("<b>Primary AI Prediction</b>", meta_label),
                Paragraph("<b>Confidence / Dice</b>", meta_label),
                Paragraph("<b>Lesion / GTV Volume</b>", meta_label),
                Paragraph("<b>Tumor Voxels / Pixels</b>", meta_label)
            ],
            [
                Paragraph(f"<b><font color='{pred_color.hexval()}'>{analysis.prediction}</font></b>", ParagraphStyle("KPI1", fontName="Helvetica-Bold", fontSize=10, leading=13)),
                Paragraph(f"<b>{conf_str}</b>", ParagraphStyle("KPI2", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=navy_dark)),
                Paragraph(f"<b>{vol_cm3} cm&sup3;</b>" if vol_cm3 != 'N/A' else "N/A", ParagraphStyle("KPI3", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=navy_dark)),
                Paragraph(f"<b>{voxels:,}</b>" if isinstance(voxels, int) else f"<b>{voxels}</b>", ParagraphStyle("KPI4", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=navy_dark))
            ]
        ]

    kpi_table = Table(kpi_data, colWidths=[2.2 * inch, 1.6 * inch, 1.7 * inch, 1.7 * inch])
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.white),
        ("BOX", (0, 0), (-1, -1), 1, border_color),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))
    story.append(kpi_table)

    # Class probabilities breakdown table for Classification (MRI & CT)
    if analysis.probabilities and not is_mri_seg:
        story.append(Spacer(1, 6))
        prob_headers = [Paragraph(f"<b>{k}</b>", meta_label) for k in analysis.probabilities.keys()]
        prob_cells = []
        for v in analysis.probabilities.values():
            val_pct = v if v > 1 else (v * 100)
            prob_cells.append(Paragraph(f"<b>{val_pct:.2f}%</b>", ParagraphStyle("ProbVal", fontName="Helvetica", fontSize=9, leading=12, alignment=1, textColor=navy_dark)))
        
        num_probs = len(prob_headers)
        p_col_w = (7.2 / num_probs) * inch
        prob_table = Table([prob_headers, prob_cells], colWidths=[p_col_w] * num_probs)
        prob_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f8fafc")),
            ("BACKGROUND", (0, 1), (-1, 1), colors.white),
            ("BOX", (0, 0), (-1, -1), 1, border_color),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(prob_table)

    # Spatial Segmentation Metrics Table for MRI Segmentation
    if is_mri_seg and spatial_metrics:
        story.append(Spacer(1, 6))
        seg_kpi_headers = [
            Paragraph("<b>Tumor Pixels</b>", meta_label),
            Paragraph("<b>Dominant Subtype</b>", meta_label),
            Paragraph("<b>Coverage (%)</b>", meta_label),
            Paragraph("<b>Test Accuracy</b>", meta_label),
            Paragraph("<b>Test F1 Score</b>", meta_label)
        ]
        tumor_px_val = spatial_metrics.get('tumor_pixels', 0)
        seg_kpi_values = [
            Paragraph(f"<b>{tumor_px_val:,} px</b>" if isinstance(tumor_px_val, (int, float)) else f"<b>{tumor_px_val}</b>", meta_value),
            Paragraph(f"<b>{spatial_metrics.get('dominant_tumor_type', analysis.prediction)}</b>", meta_value),
            Paragraph(f"<b>{spatial_metrics.get('tumor_area_percentage', 0)}%</b>", meta_value),
            Paragraph(f"<b>{spatial_metrics.get('reported_accuracy', 99.12)}%</b>", meta_value),
            Paragraph(f"<b>{spatial_metrics.get('reported_f1', 82.21)}%</b>", meta_value)
        ]
        seg_table = Table([seg_kpi_headers, seg_kpi_values], colWidths=[1.44 * inch] * 5)
        seg_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f8fafc")),
            ("BACKGROUND", (0, 1), (-1, 1), colors.white),
            ("BOX", (0, 0), (-1, -1), 1, border_color),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(seg_table)

    story.append(Spacer(1, 10))

    # 4. Multi-Panel Medical Visualizations
    story.append(Paragraph("Multi-Panel Radiological Visualizations", section_heading))
    
    gen_dir = os.path.join(Config.GENERATED_FOLDER, analysis.analysis_id)
    
    orig_path = None
    mask_p = None
    overlay_p = None
    heatmap_p = None

    if analysis.result_path:
        p = os.path.join(Config.BASE_DIR, analysis.result_path.lstrip("/").replace("/", os.sep))
        if os.path.exists(p): orig_path = p

    if analysis.mask_path:
        p = os.path.join(Config.BASE_DIR, analysis.mask_path.lstrip("/").replace("/", os.sep))
        if os.path.exists(p): mask_p = p

    if analysis.overlay_path:
        p = os.path.join(Config.BASE_DIR, analysis.overlay_path.lstrip("/").replace("/", os.sep))
        if os.path.exists(p): overlay_p = p

    # Fallback to generated folder slices if multi-slice
    if os.path.exists(gen_dir):
        if not orig_path and os.path.exists(os.path.join(gen_dir, "original_mri.png")):
            orig_path = os.path.join(gen_dir, "original_mri.png")
        if not mask_p and os.path.exists(os.path.join(gen_dir, "tumor_mask.png")):
            mask_p = os.path.join(gen_dir, "tumor_mask.png")
        if not overlay_p and os.path.exists(os.path.join(gen_dir, "segmentation_overlay.png")):
            overlay_p = os.path.join(gen_dir, "segmentation_overlay.png")
        if not overlay_p and os.path.exists(os.path.join(gen_dir, "gradcam_overlay.png")):
            overlay_p = os.path.join(gen_dir, "gradcam_overlay.png")

    img_table_row = []
    label_table_row = []

    if is_mri_seg:
        img_size = 1.95 * inch
        available_views = [
            ("Original MRI Scan", orig_path),
            ("Predicted Tumor Mask", mask_p),
            ("Boundary Overlay", overlay_p)
        ]
    elif analysis.modality == "MRI":
        img_size = 2.2 * inch
        available_views = [
            ("Original MRI Scan", orig_path),
            ("Grad-CAM Explainability", overlay_p)
        ]
    else:
        img_size = 1.65 * inch
        available_views = [
            ("Original Scan", orig_path),
            ("Segmentation Mask", mask_p),
            ("Colormap Overlay", overlay_p),
            ("Metabolic Heatmap", heatmap_p)
        ]

    for title, img_file in available_views:
        if img_file and os.path.exists(img_file):
            try:
                rl_img = RLImage(img_file, width=img_size, height=img_size)
                img_table_row.append(rl_img)
                label_table_row.append(Paragraph(f"<b>{title}</b>", ParagraphStyle("ImgLabel", fontName="Helvetica", fontSize=8, alignment=1, textColor=navy_dark)))
            except Exception:
                pass

    if img_table_row:
        num_cols = len(img_table_row)
        col_w = (7.2 / num_cols) * inch
        vis_table = Table([img_table_row, label_table_row], colWidths=[col_w] * num_cols)
        vis_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f8fafc")),
            ("BOX", (0, 0), (-1, -1), 1, border_color),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
        ]))
        story.append(vis_table)
    else:
        story.append(Paragraph("Visual rendering images recorded in system archive.", body_text))

    story.append(Spacer(1, 10))

    # 5. Model Architecture & Specifications Table
    story.append(Paragraph("Model Architecture & Empirical Benchmark Specifications", section_heading))
    
    if analysis.modality == "PET":
        arch_name = "nnU-Net v2 PlainConvUNet (3D Full Resolution)"
        eval_method = "5-Fold Cross-Validation Ensemble (Folds 0-4)"
        benchmark_score = "69.62% Mean Dice (292 Cohort Studies)"
        voxel_spec = f"Target Spacing: 2.0x2.0x2.0 mm | Matrix: {dimensions}"
    elif is_mri_seg:
        arch_name = "U-Net with ResNet-34 Encoder (4 Classes — PyTorch / SMP)"
        eval_method = "Test performance against synthetic/pseudo segmentation masks"
        benchmark_score = "99.12% Accuracy | 88.30% Precision | 80.64% Recall | 82.21% F1 | Loss: 0.3959"
        voxel_spec = "Input Resolution: 256x256x3 (RGB) | Classes: 0:BG, 1:Glioma, 2:Meningioma, 3:Pituitary | Model: mri_4class_segmentation.pth"
    elif analysis.modality == "MRI":
        arch_name = "EfficientNet-B0 Deep CNN Classifier (TensorFlow / Keras)"
        eval_method = "Independent Test Dataset Benchmark"
        benchmark_score = "99.31% Accuracy | 99.0% Precision | 99.0% Recall | 99.0% F1-Score"
        voxel_spec = "Input Resolution: 224x224x3 (RGB) | Softmax Multi-Class Probability Calibration"
    else:
        arch_name = "EfficientNet-B0 Deep CNN Classifier"
        eval_method = "Stratified 4-Fold Cross-Validation"
        benchmark_score = "96.5% Accuracy | 97.1% Specificity"
        voxel_spec = "Input Resolution: 224x224 | Softmax Probability Calibration"

    spec_data = [
        [Paragraph("<b>Model Name:</b>", meta_label), Paragraph(analysis.model_name, meta_value)],
        [Paragraph("<b>Architecture:</b>", meta_label), Paragraph(arch_name, meta_value)],
        [Paragraph("<b>Validation Method:</b>", meta_label), Paragraph(eval_method, meta_value)],
        [Paragraph("<b>Benchmark Score:</b>", meta_label), Paragraph(f"<b>{benchmark_score}</b>", meta_value)],
        [Paragraph("<b>Processing Details:</b>", meta_label), Paragraph(voxel_spec, meta_value)]
    ]

    spec_table = Table(spec_data, colWidths=[2.0 * inch, 5.2 * inch])
    spec_table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 1, border_color),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(spec_table)
    story.append(Spacer(1, 10))

    # 6. Clinical Cautions, Limitations & Sign-off
    story.append(Paragraph("Clinical Decision-Support Notices & Cautions", section_heading))
    caution_p = Paragraph(
        "<b>CLINICAL CAUTION:</b> This analysis was computed by multimodal deep learning AI models designed strictly for investigative research and clinical decision assistance. The delineated volumes, segmented regions, and probability classifications do not constitute a definitive medical diagnosis. All findings and gross tumor volume bounds must be independently verified by a board-certified radiologist, radiation oncologist, or medical physicist before clinical intervention or surgical planning.",
        caution_text
    )
    
    caution_box = Table([[caution_p]], colWidths=[7.2 * inch])
    caution_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fffbeb")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#fef3c7")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(caution_box)
    story.append(Spacer(1, 12))

    # 7. Signature & Verification Row
    sig_data = [
        [
            Paragraph("<b>Analyzing Physician / Researcher:</b><br/><br/>________________________________________<br/>" + user_fullname, ParagraphStyle("Sig1", fontName="Helvetica", fontSize=8, leading=11, textColor=navy_dark)),
            Paragraph("<b>Verification & Review:</b><br/><br/>________________________________________<br/>Date: ________________________", ParagraphStyle("Sig2", fontName="Helvetica", fontSize=8, leading=11, textColor=navy_dark))
        ]
    ]
    sig_table = Table(sig_data, colWidths=[3.6 * inch, 3.6 * inch])
    sig_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(sig_table)

    # Build Document
    doc.build(story)
    buffer.seek(0)
    return buffer
