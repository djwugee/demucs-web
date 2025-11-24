import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import {
  createBrowserRouter,
  Navigate,
  RouterProvider,
} from "react-router-dom";

import "/public/styles.scss";

import Layout from "./components/layout";
import IndexPage from "./pages/index/page";
import ResultPage from "./pages/result/page";

const router = createBrowserRouter([
  {
    path: "/",
    element: <IndexPage />,
  },
  {
    path: "/result/:id",
    element: <ResultPage />,
  },
  {
    path: "*",
    element: <Navigate to="/" />,
  },
]);

const root = document.getElementById("app-root");
if (root) {
  createRoot(root).render(
    <StrictMode>
      <Layout>
        <RouterProvider router={router} />
      </Layout>
    </StrictMode>,
  );
}
