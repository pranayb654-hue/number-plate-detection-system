import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "BharatANPR — Automated Number Plate Detection & Recognition",
  description:
    "End-to-end Indian vehicle license plate detection and OCR system using OpenCV contour analysis, adaptive preprocessing, and Tesseract LSTM OCR.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="font-sans antialiased">{children}</body>
    </html>
  );
}
