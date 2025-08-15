// src/PdfViewer.js
import React, { useRef, useState, useEffect } from "react";
import { Document, Page, pdfjs } from "react-pdf";
// CSS imports are handled via CDN in public/index.html

// Use worker from public directory for compatibility
pdfjs.GlobalWorkerOptions.workerSrc = `${process.env.PUBLIC_URL}/pdf.worker.min.js`;

export default function PdfViewer({ pdfId, pageNo = 0, onExtracted }) {
  const [fileUrl, setFileUrl] = useState(null);
  const [numPages, setNumPages] = useState(null);
  const [pdfPageDims, setPdfPageDims] = useState({ width: 0, height: 0 }); // PDF points
  const containerRef = useRef(null);
  const [dragRect, setDragRect] = useState(null);
  const dragState = useRef({ dragging: false, startX: 0, startY: 0 });

  // We fetch the uploaded PDF from backend (it is saved in upload dir)
  // We'll construct a simple URL that the backend serves if you expose it. If not,
  // we use the page_info endpoint to compute coords and then call select_region without file GET.
  // Here we skip fetching file bytes; the Document component accepts a URL or file blob.
  // Easiest path: request the file from backend via /uploaded_pdfs/<pdfId>.pdf
  // But our backend doesn't expose a direct static route by default; for dev you can temporarily
  // construct: http://127.0.0.1:8000/uploaded_pdfs/<pdfId>.pdf if you serve static files.
  // As a robust approach we won't rely on Document downloading file; instead user can upload directly in frontend next version.
  //
  // For the demo we'll instead load the PDF via a blob fetched from the backend upload location:
  useEffect(() => {
    if (!pdfId) return;
    // backend stores uploaded at /uploaded_pdfs/<pdfId>.pdf; fetch it
    (async () => {
      try {
 const res = await fetch('http://localhost:8000/uploaded_pdfs/' + pdfId + '.pdf');
        if (!res.ok) {
          // try direct download endpoint not present -> alert user
          console.warn("Direct PDF fetch failed, make sure backend serves uploaded_pdfs folder.");
          return;
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        setFileUrl(url);
      } catch (e) {
        console.warn("Error fetching PDF file:", e);
      }
    })();
  }, [pdfId]);

  // Handle PDF page load to get original page dimensions (PDF points)
  async function onPageLoad(page) {
    const viewport = page.getViewport({ scale: 1 });
    setPdfPageDims({ width: viewport.width, height: viewport.height });
  }

  // Mouse handlers for drag selection
  function onMouseDown(e) {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    dragState.current = { dragging: true, startX: x, startY: y };
    setDragRect({ x, y, w: 0, h: 0 });
  }
  function onMouseMove(e) {
    if (!dragState.current.dragging || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const sx = dragState.current.startX;
    const sy = dragState.current.startY;
    const left = Math.min(sx, x);
    const top = Math.min(sy, y);
    const w = Math.abs(x - sx);
    const h = Math.abs(y - sy);
    setDragRect({ x: left, y: top, w, h });
  }
  async function onMouseUp(e) {
    if (!dragState.current.dragging || !containerRef.current) return;
    dragState.current.dragging = false;
    // compute normalized coords relative to displayed canvas
    const cont = containerRef.current;
    const contRect = cont.getBoundingClientRect();
    const { x, y, w, h } = dragRect || {};
    if (!w || !h) {
      setDragRect(null);
      return;
    }
    const x0_norm = x / contRect.width;
    const y0_norm = y / contRect.height;
    const x1_norm = (x + w) / contRect.width;
    const y1_norm = (y + h) / contRect.height;

    // Convert normalized coords to PDF points using page_info
    try {
      // pageNo param follows zero-based in backend
      const resp = await fetch(`/page_info/${pdfId}/${pageNo}`);
      const info = await resp.json();
      const pageW = info.width, pageH = info.height;
      // PDF points coordinates (x0,y0,x1,y1)
      const pdf_x0 = x0_norm * pageW;
      const pdf_y0 = y0_norm * pageH;
      const pdf_x1 = x1_norm * pageW;
      const pdf_y1 = y1_norm * pageH;

      // Call backend to extract text for this rect
      const selResp = await fetch("/select_region", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pdf_id: pdfId,
          page_no: pageNo,
          rect: [pdf_x0, pdf_y0, pdf_x1, pdf_y1],
        }),
      });
      const selJson = await selResp.json();
      const extracted = selJson.extracted_text;
      onExtracted && onExtracted(extracted);
    } catch (err) {
      console.error("Selection error:", err);
      alert("Error extracting selection. Check backend page_info/select_region endpoints.");
    } finally {
      setDragRect(null);
    }
  }

  return (
    <div>
      <div
        ref={containerRef}
        style={{ position: "relative", display: "inline-block", border: "1px solid #ddd" }}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
      >
        {fileUrl ? (
          <Document file={fileUrl} onLoadSuccess={({ numPages }) => setNumPages(numPages)}>
            <Page pageNumber={pageNo + 1} width={600} onLoadSuccess={onPageLoad} />
          </Document>
        ) : (
          <div style={{ width: 600, height: 800, display: "flex", alignItems: "center", justifyContent: "center" }}>
            <div>Loading PDF preview — ensure backend serves uploaded_pdfs or upload from frontend.</div>
          </div>
        )}

        {/* selection rectangle overlay */}
        {dragRect && (
          <div
            style={{
              position: "absolute",
              left: dragRect.x,
              top: dragRect.y,
              width: dragRect.w,
              height: dragRect.h,
              border: "2px dashed #007bff",
              background: "rgba(0,123,255,0.12)",
              pointerEvents: "none",
            }}
          />
        )}
      </div>

      <div style={{ marginTop: 8 }}>
        <small>PDF page dimensions (PDF points): {pdfPageDims.width} × {pdfPageDims.height}</small>
      </div>
    </div>
  );
}
