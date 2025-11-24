import { AnimatePresence, motion } from "framer-motion";
import { FileMusicIcon, Trash2Icon } from "lucide-react";
import { Link } from "react-router-dom";

import type { ResultType } from "~/db/schema";
import DeleteItem from "~/components/delete-item";
import { Badge } from "~/components/ui/badge";
import { Spinner } from "~/components/ui/spinner";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "~/components/ui/tooltip";
import { useResultPolling } from "~/hooks/use-result-polling";

export default function ResultItem({
  initialData,
}: {
  initialData: ResultType;
}) {
  const result = useResultPolling(initialData);

  return (
    <div className="flex w-full items-center justify-between border-b px-2 py-3 last:border-b-0">
      <div className="flex items-center space-x-4">
        <FileMusicIcon size={28} />
        <div className="flex flex-col">
          <Link
            to={`/result/${result.id}`}
            className="max-w-44 truncate font-medium hover:underline"
          >
            {result.name}
          </Link>
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <p className="max-w-28 truncate text-sm text-muted-foreground">
                  Expires in{" "}
                  {new Date(result.expiresAt).toLocaleTimeString("en-US", {
                    hour: "numeric",
                    minute: "numeric",
                    hour12: true,
                  })}
                </p>
              </TooltipTrigger>
              <TooltipContent>
                <p>
                  {new Date(result.expiresAt).toLocaleDateString("en-US", {
                    dateStyle: "medium",
                  })}
                  ,{" "}
                  {new Date(result.expiresAt).toLocaleTimeString("en-US", {
                    timeStyle: "medium",
                  })}
                </p>
              </TooltipContent>
            </Tooltip>
          </TooltipProvider>
        </div>
      </div>
      <div className="flex items-center space-x-2">
        <AnimatePresence>
          {result.status === "processing" && (
            <motion.div
              initial={{ opacity: 0, scale: 0.5 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.5 }}
            >
              <Badge variant="outline" className="space-x-1.5">
                <Spinner size={12} />
                <p>Processing</p>
              </Badge>
            </motion.div>
          )}
          {result.status === "error" && (
            <Badge variant="destructive">Error</Badge>
          )}
          {result.status === "success" && (
            <Badge variant="secondary">Done</Badge>
          )}
        </AnimatePresence>
        <DeleteItem id={result.id} name={result.name} variant="ghost" size="sm">
          <Trash2Icon />
        </DeleteItem>
      </div>
    </div>
  );
}
