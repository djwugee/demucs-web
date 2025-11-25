
const {
  StrictMode,
  useState,
  useEffect,
  useCallback,
  forwardRef,
  createContext,
  useContext,
} = React;
const { createRoot } = ReactDOM;
const {
  createBrowserRouter,
  Navigate,
  RouterProvider,
  useParams,
  Link,
} = ReactRouterDOM;
const {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} = RadixUI;
const { TooltipProvider, Tooltip, TooltipTrigger, TooltipContent } = RadixUI;
const { AnimatePresence, motion } = FramerMotion;

// lib/utils.ts
function cn(...inputs) {
  return twMerge(clsx(inputs));
}

// lib/dsp.ts
const N_FFT = 4096;
const N_HOP = 1024;

function hannWindow(length) {
  const window = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    window[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (length - 1)));
  }
  return window;
}

function pad(audio) {
  const padding = N_FFT / 2;
  const padded = new Float32Array(audio.length + 2 * padding);

  padded.set(audio, padding);

  for (let i = 0; i < padding; i++) {
    const padIndex = padding - 1 - i;
    const audioIndex = i + 1;
    padded[padIndex] = audio[audioIndex];
  }

  const rightStart = padding + audio.length;
  for (let i = 0; i < padding; i++) {
    const padIndex = rightStart + i;
    const audioIndex = audio.length - 2 - i;
    padded[padIndex] = audio[audioIndex];
  }

  return padded;
}

function stft(audio) {
  const [left, right] = audio;
  const paddedLeft = pad(left);
  const paddedRight = pad(right);
  const window = hannWindow(N_FFT);
  const numFrames = Math.floor((paddedLeft.length - N_FFT) / N_HOP) + 1;
  const spectrogram = new Float32Array(numFrames * (N_FFT / 2 + 1) * 4);

  const fftInstance = new fft(N_FFT, false);

  for (let i = 0; i < numFrames; i++) {
    const frameLeft = paddedLeft.slice(i * N_HOP, i * N_HOP + N_FFT);
    const frameRight = paddedRight.slice(i * N_HOP, i * N_HOP + N_FFT);
    for (let j = 0; j < N_FFT; j++) {
      frameLeft[j] *= window[j];
      frameRight[j] *= window[j];
    }
    const outLeft = fftInstance.createComplexArray();
    const outRight = fftInstance.createComplexArray();
    fftInstance.transform(outLeft, frameLeft);
    fftInstance.transform(outRight, frameRight);

    for (let j = 0; j < N_FFT / 2 + 1; j++) {
      const baseIndex = i * (N_FFT / 2 + 1) * 4 + j * 4;
      spectrogram[baseIndex] = outLeft[j * 2];
      spectrogram[baseIndex + 1] = outLeft[j * 2 + 1];
      spectrogram[baseIndex + 2] = outRight[j * 2];
      spectrogram[baseIndex + 3] = outRight[j * 2 + 1];
    }
  }

  return new ort.Tensor("float32", spectrogram, [
    1,
    4,
    N_FFT / 2 + 1,
    numFrames,
  ]);
}

function istft(spectrogram) {
  const [_, __, numBins, numFrames] = spectrogram.dims;
  const audioLeft = new Float32Array(numFrames * N_HOP + N_FFT).fill(0);
  const audioRight = new Float32Array(numFrames * N_HOP + N_FFT).fill(0);
  const window = hannWindow(N_FFT);
  const fftInstance = new fft(N_FFT, true);

  for (let i = 0; i < numFrames; i++) {
    const frameData = spectrogram.data.slice(
      i * numBins * 4,
      (i + 1) * numBins * 4
    );
    const complexFrameLeft = fftInstance.createComplexArray();
    const complexFrameRight = fftInstance.createComplexArray();

    for (let j = 0; j < numBins; j++) {
      complexFrameLeft[j * 2] = frameData[j * 4];
      complexFrameLeft[j * 2 + 1] = frameData[j * 4 + 1];
      complexFrameRight[j * 2] = frameData[j * 4 + 2];
      complexFrameRight[j * 2 + 1] = frameData[j * 4 + 3];
    }
    for (let j = 1; j < numBins - 1; j++) {
      complexFrameLeft[(N_FFT - j) * 2] = frameData[j * 4];
      complexFrameLeft[(N_FFT - j) * 2 + 1] = -frameData[j * 4 + 1];
      complexFrameRight[(N_FFT - j) * 2] = frameData[j * 4 + 2];
      complexFrameRight[(N_FFT - j) * 2 + 1] = -frameData[j * 4 + 3];
    }

    const outLeft = fftInstance.createComplexArray();
    const outRight = fftInstance.createComplexArray();
    fftInstance.transform(outLeft, complexFrameLeft);
    fftInstance.transform(outRight, complexFrameRight);

    for (let j = 0; j < N_FFT; j++) {
      audioLeft[i * N_HOP + j] += outLeft[j * 2] * window[j];
      audioRight[i * N_HOP + j] += outRight[j * 2] * window[j];
    }
  }

  const padding = N_FFT / 2;
  return [
    audioLeft.slice(padding, audioLeft.length - padding),
    audioRight.slice(padding, audioRight.length - padding),
  ];
}

// lib/demucs.ts
const SEGMENT_LENGTH = 44100 * 10;
const OVERLAP_LENGTH = 44100 * 1;

function crossfade(segment1, segment2, overlap) {
  const resultL = new Float32Array(
    segment1[0].length + segment2[0].length - overlap
  );
  const resultR = new Float32Array(
    segment1[1].length + segment2[1].length - overlap
  );
  resultL.set(segment1[0].slice(0, segment1[0].length - overlap));
  resultR.set(segment1[1].slice(0, segment1[1].length - overlap));
  for (let i = 0; i < overlap; i++) {
    const fadeOut = 1 - i / overlap;
    const fadeIn = i / overlap;
    const offset = segment1[0].length - overlap;
    resultL[offset + i] =
      segment1[0][offset + i] * fadeOut + segment2[0][i] * fadeIn;
    resultR[offset + i] =
      segment1[1][offset + i] * fadeOut + segment2[1][i] * fadeIn;
  }
  resultL.set(
    segment2[0].slice(overlap),
    segment1[0].length - overlap + overlap
  );
  resultR.set(
    segment2[1].slice(overlap),
    segment1[1].length - overlap + overlap
  );
  return [resultL, resultR];
}

function toWav(float32Array, sampleRate) {
  let buffer = new ArrayBuffer(44 + float32Array.length * 2);
  let view = new DataView(buffer);

  writeUTFBytes(view, 0, "RIFF");
  view.setUint32(4, 36 + float32Array.length * 2, true);
  writeUTFBytes(view, 8, "WAVE");

  writeUTFBytes(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 2, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 16, true);

  writeUTFBytes(view, 36, "data");
  view.setUint32(40, float32Array.length * 2, true);

  let lng = float32Array.length;
  let index = 44;
  let volume = 1;
  for (let i = 0; i < lng; i++) {
    view.setInt16(index, float32Array[i] * (0x7fff * volume), true);
    index += 2;
  }

  return new Blob([view], { type: "audio/wav" });
}

function writeUTFBytes(view, offset, string) {
  let lng = string.length;
  for (let i = 0; i < lng; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

async function separate(file, twoStems) {
  const model = twoStems ? "./htdemucs_optimized.onnx" : "./htdemucs.onnx";
  const session = await ort.InferenceSession.create(model);

  const audioBuffer = await file.arrayBuffer();
  const audioContext = new AudioContext();
  const decodedAudio = await audioContext.decodeAudioData(audioBuffer);
  const audioData = [
    decodedAudio.getChannelData(0),
    decodedAudio.getChannelData(1),
  ];

  const segmentsL = [];
  const segmentsR = [];
  for (
    let i = 0;
    i < audioData[0].length;
    i += SEGMENT_LENGTH - OVERLAP_LENGTH
  ) {
    segmentsL.push(audioData[0].slice(i, i + SEGMENT_LENGTH));
    segmentsR.push(audioData[1].slice(i, i + SEGMENT_LENGTH));
  }

  const numStems = twoStems ? 2 : 4;
  const processedSegments = Array(numStems)
    .fill(0)
    .map(() => []);

  for (let i = 0; i < segmentsL.length; i++) {
    const spectrogram = stft([segmentsL[i], segmentsR[i]]);
    const mixTensor = new ort.Tensor("float32", [
      ...segmentsL[i],
      ...segmentsR[i],
    ], [1, 2, segmentsL[i].length]);
    const feeds = {
      mix: mixTensor,
      x: spectrogram,
    };
    const results = await session.run(feeds);
    const out_x = results.out_x;
    const out_xt = results.out_xt;

    const stemLengthX = out_x.data.length / numStems;
    const stemLengthXt = out_xt.data.length / numStems;

    for (let s = 0; s < numStems; s++) {
      const stem_out_x_data = out_x.data.slice(
        s * stemLengthX,
        (s + 1) * stemLengthX
      );
      const stem_out_x = new ort.Tensor("float32", stem_out_x_data, [
        1,
        4,
        out_x.dims[2],
        out_x.dims[3],
      ]);
      const separatedAudio = istft(stem_out_x);
      const timeDomainResidual = out_xt.data.slice(
        s * stemLengthXt,
        (s + 1) * stemLengthXt
      );
      for (let j = 0; j < separatedAudio[0].length; j++) {
        separatedAudio[0][j] += timeDomainResidual[j];
        separatedAudio[1][j] +=
          timeDomainResidual[j + separatedAudio[0].length];
      }
      processedSegments[s].push(separatedAudio);
    }
  }

  const finalAudios = [];
  for (let s = 0; s < numStems; s++) {
    let finalAudio = processedSegments[s][0];
    for (let i = 1; i < processedSegments[s].length; i++) {
      finalAudio = crossfade(
        finalAudio,
        processedSegments[s][i],
        OVERLAP_LENGTH
      );
    }
    finalAudios.push(finalAudio);
  }

  const blobs = finalAudios.map((audio) => {
    const interleaved = new Float32Array(
      audio[0].length + audio[1].length
    );
    for (let i = 0; i < audio[0].length; i++) {
      interleaved[i * 2] = audio[0][i];
      interleaved[i * 2 + 1] = audio[1][i];
    }
    return toWav(interleaved, decodedAudio.sampleRate);
  });

  return blobs;
}

// components/ui/spinner.tsx
const Spinner = ({ size = 16 }) => {
  return (
    <span
      className="spinner"
      style={{
        "--spinner-size": `${size}px`,
      }}
    >
      <span className="spinner-leaf" />
      <span className="spinner-leaf" />
      <span className="spinner-leaf" />
      <span className="spinner-leaf" />
      <span className="spinner-leaf" />
      <span className="spinner-leaf" />
      <span className="spinner-leaf" />
      <span className="spinner-leaf" />
    </span>
  );
};

// components/ui/badge.tsx
const badgeVariants = cva(
  "inline-flex items-center rounded-md border px-2.5 py-0.5 text-xs font-semibold transition-colors focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2",
  {
    variants: {
      variant: {
        default:
          "border-transparent bg-primary text-primary-foreground shadow hover:bg-primary/80",
        secondary:
          "border-transparent bg-secondary text-secondary-foreground hover:bg-secondary/80",
        destructive:
          "border-transparent bg-destructive text-destructive-foreground shadow hover:bg-destructive/80",
        outline: "text-foreground",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
);

const Badge = ({ className, variant, ...props }) => {
  return (
    <div
      className={cn(badgeVariants({ variant }), className)}
      {...props}
    />
  );
};

// components/delete-item.tsx
const DeleteItem = ({ id, name, withTooltip = false, ...props }) => {
  const [open, setOpen] = useState(false);

  const deleteItem = useCallback(async () => {
    await fetch(`/api/result/${id}`, {
      method: "DELETE",
    });

    if (window.location.pathname === "/") {
      window.location.reload();
    } else {
      window.location.replace("/");
    }
  }, [id]);

  return (
    <>
      {withTooltip && (
        <Tooltip>
          <TooltipTrigger asChild>
            <Button {...props} onClick={() => setOpen(true)} />
          </TooltipTrigger>
          <TooltipContent side="bottom">
            <p>Delete</p>
          </TooltipContent>
        </Tooltip>
      )}
      <AlertDialog open={open} onOpenChange={setOpen}>
        {!withTooltip && (
          <AlertDialogTrigger asChild>
            <Button {...props} />
          </AlertDialogTrigger>
        )}
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Are you absolutely sure?</AlertDialogTitle>
            <AlertDialogDescription>
              You're about to delete "{name}". You cannot undo this
              action.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction onClick={deleteItem}>
              Continue
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
};

// hooks/use-result-polling.ts
const useResultPolling = (initialData) => {
  const [result, setResult] = useState(initialData);

  useEffect(() => {
    if (result.status === "processing") {
      const interval = setInterval(async () => {
        const data = await fetch(`/api/result/${result.id}`).then(
          (res) => res.json()
        );
        setResult(data);
      }, 1000);
      return () => clearInterval(interval);
    }
  }, [result]);

  return result;
};

// pages/index/components/result-item.tsx
const ResultItem = ({ initialData }) => {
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
                  {new Date(result.expiresAt).toLocaleTimeString(
                    "en-US",
                    {
                      hour: "numeric",
                      minute: "numeric",
                      hour12: true,
                    }
                  )}
                </p>
              </TooltipTrigger>
              <TooltipContent>
                <p>
                  {new Date(result.expiresAt).toLocaleDateString(
                    "en-US",
                    {
                      dateStyle: "medium",
                    }
                  )}
                  ,{" "}
                  {new Date(result.expiresAt).toLocaleTimeString(
                    "en-US",
                    {
                      timeStyle: "medium",
                    }
                  )}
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
        <DeleteItem
          id={result.id}
          name={result.name}
          variant="ghost"
          size="sm"
        >
          <Trash2Icon />
        </DeleteItem>
      </div>
    </div>
  );
};

// pages/index/components/form.tsx
const STEM_LABELS_FOUR = ["Drums", "Bass", "Other", "Vocals"];
const STEM_LABELS_TWO = ["Instrumental", "Vocals"];

const Form = () => {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState([]);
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
            "flex w-full max-w-sm flex-col items-center space-y-6 rounded-lg bg-card p-8 text-card-foreground shadow-sm outline-dashed outline-2 outline-border"
          ),
        })}
      >
        {file ? (
          <FileMusicIcon size={48} />
        ) : (
          <UploadIcon size={48} />
        )}
        <div className="flex flex-col items-center space-y-2 text-center">
          <p>{file ? file.name : "Drag and drop your file here"}</p>
          <p className="text-sm text-muted-foreground">
            {file
              ? "or click to browse another file"
              : "or click to browse a file"}
          </p>
        </div>
        <Button onClick={open} variant="outline" type="button">
          Browse files
        </Button>
        <input {...getInputProps()} />
      </div>
      <div className="flex items-center space-x-2">
        <Switch
          id="two-stems"
          checked={twoStems}
          onCheckedChange={setTwoStems}
        />
        <Label htmlFor="two-stems">
          Only separate vocals and instrumental
        </Label>
      </div>
      <Button
        className="group"
        type="button"
        onClick={handleSeparate}
        disabled={!file || loading}
      >
        {loading ? "Separating..." : "Separate"} <ChevronRight />
      </Button>

      {results.length > 0 && (
        <div className="flex w-full max-w-lg flex-col items-center space-y-4">
          <h2 className="text-2xl font-bold">Results</h2>
          <div className="grid w-full grid-cols-2 gap-4">
            {results.map((blob, i) => (
              <div
                key={i}
                className="flex flex-col items-center space-y-2"
              >
                <p className="font-medium">{stemLabels[i]}</p>
                <audio
                  controls
                  src={URL.createObjectURL(blob)}
                  className="w-full"
                />
                <Button asChild variant="outline">
                  <a
                    href={URL.createObjectURL(blob)}
                    download={`${stemLabels[i]}.wav`}
                  >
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
};

// components/ui/button.tsx
const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-full text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:size-4 [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        default:
          "bg-primary text-primary-foreground shadow hover:bg-primary/90",
        destructive:
          "bg-destructive text-destructive-foreground shadow-sm hover:bg-destructive/90",
        outline:
          "border border-input bg-background shadow-sm hover:bg-accent hover:text-accent-foreground",
        secondary:
          "bg-secondary text-secondary-foreground shadow-sm hover:bg-secondary/80",
        ghost: "hover:bg-accent hover:text-accent-foreground",
        link: "text-primary underline-offset-4 hover:underline",
      },
      size: {
        default: "h-9 px-4 py-2",
        sm: "h-8 rounded-full px-3 text-xs",
        lg: "h-10 rounded-full px-8",
        icon: "h-9 w-9",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
);

const Button = forwardRef(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : "button";
    return (
      <Comp
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    );
  }
);
Button.displayName = "Button";

// components/icons/github.tsx
const GitHub = ({ size, className }) => {
  return (
    <svg
      role="img"
      viewBox="0 0 24 24"
      width={size}
      height={size}
      className={className}
      xmlns="http://www.w3.org/2000/svg"
    >
      <title>GitHub</title>
      <path
        fill="currentColor"
        d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12"
      />
    </svg>
  );
};

// components/theme-toggle.tsx
const ThemeToggle = () => {
  const [theme, _setTheme] = useState(() => {
    if (typeof window === "undefined") {
      return "system";
    }
    return localStorage.getItem("theme") ?? "system";
  });

  useEffect(() => {
    const root = window.document.documentElement;

    root.classList.remove("light", "dark");

    if (theme === "system") {
      const systemTheme = window.matchMedia(
        "(prefers-color-scheme: dark)"
      ).matches
        ? "dark"
        : "light";

      root.classList.add(systemTheme);
      return;
    }

    root.classList.add(theme);
  }, [theme]);

  const setTheme = useCallback((theme) => {
    localStorage.setItem("theme", theme);
    _setTheme(theme);
  }, []);

  const toggleTheme = useCallback(() => {
    if (theme === "light") {
      setTheme("dark");
    } else if (theme === "dark") {
      setTheme("light");
    } else {
      const newTheme = window.matchMedia(
        "(prefers-color-scheme: dark)"
      ).matches
        ? "light"
        : "dark";
      setTheme(newTheme);
    }
  }, [setTheme, theme]);

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button size="icon" variant="ghost" onClick={toggleTheme}>
          <SunIcon size={16} className="dark:hidden" />
          <MoonIcon size={16} className="hidden dark:block" />
          <span className="sr-only">Toggle theme</span>
        </Button>
      </TooltipTrigger>
      <TooltipContent side="bottom">
        <p>Toggle theme</p>
      </TooltipContent>
    </Tooltip>
  );
};

// components/header.tsx
const Header = () => {
  return (
    <header className="sticky top-0 z-50 flex h-14 w-full border-b border-[#0a0a0a1a] bg-background/50 backdrop-blur-md dark:border-[#e5e5e526] lg:px-4">
      <div className="container flex w-full items-center justify-between">
        <a
          className="flex items-center space-x-2 transition-opacity hover:opacity-80"
          href="/"
        >
          <AudioLines size={16} />
          <span className="font-medium">demucs-web</span>
        </a>
        <div className="flex items-center space-x-1">
          <GitHubLink />
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
};

const GitHubLink = () => {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button size="icon" variant="ghost" asChild>
          <a href="https://github.com/podter/demucs-web">
            <GitHub size={16} />
            <span className="sr-only">GitHub</span>
          </a>
        </Button>
      </TooltipTrigger>
      <TooltipContent side="bottom">
        <p>GitHub</p>
      </TooltipContent>
    </Tooltip>
  );
};

// components/footer.tsx
const Footer = () => {
  return (
    <footer className="flex h-[4.5rem] w-full border-t bg-background opacity-100 transition-transform duration-300 sm:h-14 lg:px-4">
      <div className="container flex w-full flex-col items-center justify-between space-y-1 py-[14px] sm:flex-row">
        <a
          className="flex items-center space-x-1.5 text-sm text-muted-foreground transition-opacity hover:opacity-80"
          href="https://podter.me"
        >
          <HeartIcon size={12} />
          <span className="font-medium">Made by Podter</span>
        </a>
        <p className="flex items-center text-sm font-medium text-muted-foreground">
          Powered by ElysiaJS, React, and Demucs
        </p>
      </div>
    </footer>
  );
};

// components/layout.tsx
const Layout = ({ children }) => {
  return (
    <TooltipProvider>
      <Header />
      {children}
      <Footer />
    </TooltipProvider>
  );
};

// pages/index/page.tsx
const IndexPage = () => {
  const [results, setResults] = useState([]);

  useEffect(() => {
    const fetchResults = async () => {
      const data = await fetch("/api/results").then((res) => res.json());
      setResults(data);
    };

    fetchResults();
  }, []);

  return (
    <main className="flex w-full flex-col items-center space-y-8 px-6 py-12 lg:pt-20">
      <h1 className="text-center text-5xl font-bold">
        Separate vocals from music tracks
      </h1>
      <p className="max-w-lg text-center text-muted-foreground">
        Isolate vocals from music tracks with AI-powered tool. Upload your
        audio file and let the magic happen.
      </p>
      <Form />
      <div className="flex w-full max-w-lg flex-col items-center">
        {results.map((result) => (
          <ResultItem initialData={result} key={result.id} />
        ))}
      </div>
    </main>
  );
};

// pages/result/page.tsx
const ResultPage = () => {
  const { id } = useParams();
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!id) return;

    const fetchData = async () => {
      const data = await fetch(`/api/result/${id}`).then((res) =>
        res.json()
      );
      setResult(data);
    };

    fetchData();
  }, [id]);

  if (!result) {
    return (
      <main className="flex w-full flex-col items-center px-4 py-12 text-center">
        <div className="flex max-w-lg flex-col items-center space-y-3">
          <div className="flex items-center space-x-2">
            <Spinner size={16} />
            <h1 className="font-medium">Loading your track</h1>
          </div>
        </div>
      </main>
    );
  }

  return <ResultData initialData={result} />;
};

// index.tsx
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
    </StrictMode>
  );
}
