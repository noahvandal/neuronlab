import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

// Model replies as markdown. react-markdown builds React elements and never injects raw HTML, so whatever the
// model writes stays text. Half-streamed markdown (an unclosed ** or ```) just renders as-is until it closes.
export default function Markdown({ text }: { text: string }) {
  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{ a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a> }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
