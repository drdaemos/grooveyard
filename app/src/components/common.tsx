import { useCallback, useState, type ComponentProps, type ReactElement, type ReactNode } from "react";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { Job } from "@/api";
import { cn } from "@/lib/utils";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";

export function Icon({ icon, className }: { icon: IconSvgElement; className?: string }) {
  return <HugeiconsIcon icon={icon} strokeWidth={2} className={className} />;
}

/** Show a tooltip on any element. */
export function Tip({ tip, children }: { tip: ReactNode; children: ReactElement }) {
  if (!tip) return children;
  return (
    <Tooltip>
      <TooltipTrigger render={children} />
      <TooltipContent>{tip}</TooltipContent>
    </Tooltip>
  );
}

/** A button with a tooltip; icon-only buttons need one. */
export function TipButton({ tip, children, ...props }: ComponentProps<typeof Button> & { tip: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger render={<Button {...props} />}>{children}</TooltipTrigger>
      <TooltipContent>{tip}</TooltipContent>
    </Tooltip>
  );
}

export function JobProgress({ job, className, barClassName = "w-48" }: { job: Job | null; className?: string; barClassName?: string }) {
  if (!job || job.status !== "running") return null;
  return (
    <div className={cn("flex items-center gap-3 text-xs text-muted-foreground", className)}>
      <Progress value={Math.round(job.progress * 100)} className={cn("shrink-0", barClassName)} />
      <span className="truncate">{job.message}</span>
    </div>
  );
}

export function ErrorText({ children }: { children: ReactNode }) {
  if (!children) return null;
  return <div className="selectable text-xs whitespace-pre-wrap text-destructive">{children}</div>;
}

type Ask = { title: string; body: ReactNode; action: string; safe?: boolean; other?: string };

/** True for the action, false for cancel, "other" for the third button. */
type Answer = boolean | "other";

export type Confirm = (a: Ask) => Promise<Answer>;

/** An in-app replacement for window.confirm: `if (await confirm({...})) ...`. */
export function useConfirm() {
  const [ask, setAsk] = useState<(Ask & { resolve: (ok: Answer) => void }) | null>(null);
  const confirm = useCallback((a: Ask) => new Promise<Answer>((resolve) => setAsk({ ...a, resolve })), []);
  const close = (ok: Answer) => {
    ask?.resolve(ok);
    setAsk(null);
  };
  const dialog = (
    <AlertDialog open={!!ask} onOpenChange={(open) => !open && close(false)}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{ask?.title}</AlertDialogTitle>
          <AlertDialogDescription>{ask?.body}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel onClick={() => close(false)}>Cancel</AlertDialogCancel>
          {ask?.other && (
            <AlertDialogAction variant="outline" onClick={() => close("other")}>
              {ask.other}
            </AlertDialogAction>
          )}
          <AlertDialogAction variant={ask?.safe ? "default" : "destructive"} onClick={() => close(true)}>
            {ask?.action}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
  return { confirm, dialog };
}
