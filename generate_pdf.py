from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import os

def create_sample_pdf(output_path):
    doc = SimpleDocTemplate(output_path, pagesize=letter)
    elements = []
    styles = getSampleStyleSheet()

    # Title
    elements.append(Paragraph("Strategic Business Report 2024", styles['Title']))
    elements.append(Paragraph("This report outlines the growth strategy and financial performance of our tech division.", styles['Normal']))
    
    # Table data
    data = [
        ['Year', 'Revenue (B$)', 'Profit (M$)', 'Growth (%)'],
        ['2021', '4.5', '450', '12%'],
        ['2022', '5.2', '510', '15%'],
        ['2023', '6.1', '620', '17%']
    ]
    
    # Create table
    t = Table(data)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 14),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0,0), (-1,-1), 1, colors.black)
    ]))
    
    elements.append(t)
    elements.append(Paragraph("<br/>As shown in the table above, the consistent growth reflects our successful market penetration.", styles['Normal']))

    doc.build(elements)
    print(f"Sample PDF created at {output_path}")

if __name__ == "__main__":
    create_sample_pdf("sample_documents/strategic_report.pdf")
