import "./style.css";
export const metadata = {
  title: "Credit risk | Ledger",
  description:
    "Assess a synthetic card account and explore tree contributions.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
