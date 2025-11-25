import { useState } from "react";
import { FileMusicIcon, UploadIcon } from "lucide-react";
import { useDropzone } from "react-dropzone";

import ChevronRight from "~/components/icons/chevron-right";
import { Button } from "~/components/ui/button";
import { Label } from "~/components/ui/label";
import { Switch } from "~/components/ui/switch";
import { cn } from "~/lib/utils";
import { separate } from "~/lib/demucs";

const STEM_LABELS_FOUR = ["Drums", "Bass", "Other", "Vocals"];
const STEM_LABELS_TWO = ["Instrumental", "Vocals"];

export default function Form() {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<Blob[]>([]);
  const [twoStems, setTwoStems] = useState(true);

  const { getRootProps, getInputProps, open } = useDropzone({
    accept: {
      "audio/*": [],
    },
    maxFiles: 1,
    multiple: false,
    onDrop: (acceptedFiles) => {
      setFile(acceptedFiles[0]);
    },
  });

  const handleSeparate = async () => {
    if (file) {
      setLoading(true);
      const blobs = await separate(file, twoStems);
      setResults(blobs);
      setLoading(false);
    }
  };

  const stemLabels = twoStems ? STEM_LABELS_TWO : STEM_LABELS_FOUR;

  return (
    <div className="flex w-full flex-col items-center space-y-6">
      <div
        {...getRootProps({
          className: cn(
            "flex w-full max-w-sm flex-col items-center space-y-6 rounded-lg bg-card p-8 text-card-foreground shadow-sm outline-dashed outline-2 outline-border",
          ),
        })}
      >
        {file ? <FileMusicIcon size={48} /> : <UploadIcon size={48} />}
        <div className="flex flex-col items-center space-y-2 text-center">
          <p>{file ? file.name : "Drag and drop your file here"}</p>
          <p className="text-sm text-muted-foreground">
            {file ? "or click to browse another file" : "or click to browse a file"}
          </p>
        </div>
        <Button onClick={open} variant="outline" type="button">
          Browse files
        </Button>
        <input {...getInputProps()} />
      </div>
      <div className="flex items-center space-x-2">
        <Switch id="two-stems" checked={twoStems} onCheckedChange={setTwoStems} />
        <Label htmlFor="two-stems">Only separate vocals and instrumental</Label>
      </div>
      <Button className="group" type="button" onClick={handleSeparate} disabled={!file || loading}>
        {loading ? "Separating..." : "Separate"} <ChevronRight />
      </Button>

      {results.length > 0 && (
        <div className="flex w-full max-w-lg flex-col items-center space-y-4">
          <h2 className="text-2xl font-bold">Results</h2>
          <div className="grid w-full grid-cols-2 gap-4">
            {results.map((blob, i) => (
              <div key={i} className="flex flex-col items-center space-y-2">
                <p className="font-medium">{stemLabels[i]}</p>
                <audio controls src={URL.createObjectURL(blob)} className="w-full" />
                <Button asChild variant="outline">
                  <a href={URL.createObjectURL(blob)} download={`${stemLabels[i]}.wav`}>
                    Download
                  </a>
                </Button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
