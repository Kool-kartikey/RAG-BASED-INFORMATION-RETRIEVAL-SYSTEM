import { Navigate, Outlet } from "react-router-dom";
import { isAuthenticated } from "@/lib/auth";
import Navbar from "./Navbar";

const AppLayout = () => {
  if (!isAuthenticated()) return <Navigate to="/" replace />;
  return (
    <div className="min-h-screen bg-background flex flex-col">
      <Navbar />
      <main className="flex-1 w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
        <Outlet />
      </main>
      <footer className="border-t py-4 px-4 sm:px-6 lg:px-8 text-center text-xs text-muted-foreground">
        <a
          href="https://kartikey-sewa.web.app"
          target="_blank"
          rel="noopener noreferrer"
          className="underline decoration-dotted underline-offset-4 hover:text-foreground transition-colors"
        >
          A Project S.E.W.A. Initiative • Architect Portfolio
        </a>
      </footer>
    </div>
  );
};

export default AppLayout;
