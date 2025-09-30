import json, re, sys, os
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(__file__), "sample_data")
PAPERS_JSON_PATH = os.path.join(DATA_DIR, "papers.json")
CORPUS_JSON_PATH = os.path.join(DATA_DIR, "corpus_analysis.json")

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")

def tokenize(text: str):
    return [w.lower() for w in WORD_RE.findall(text or "")]

def count(token, target: str):
    return sum(1 for w in token if w == target)

def get_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

class Store:
    def __init__(self):
        self.papers_full = []
        self.papers_brief = []
        self.paper_id_map = {}

        self.corpus_full = {}
        self.corpus_stats = {}
        

    def load_papers(self):
        # Load papers
        if not os.path.isfile(PAPERS_JSON_PATH):
            raise FileNotFoundError(f"Missing {PAPERS_JSON_PATH}")
        with open(PAPERS_JSON_PATH, "r", encoding="utf-8") as f:
            self.papers_full = json.load(f)

        for paper in self.papers_full:
            self.paper_id_map[paper["arxiv_id"]] = paper
            self.papers_brief.append({
                "arxiv_id": paper["arxiv_id"],
                "title": paper["title"],
                "authors": paper["authors"],
                "categories": paper["categories"],
            })

        # Load corpus analysis
        if not os.path.isfile(CORPUS_JSON_PATH):
            raise FileNotFoundError(f"Missing {CORPUS_JSON_PATH}")
        with open(CORPUS_JSON_PATH, "r", encoding="utf-8") as f:
            self.corpus_full = json.load(f)

        top_10_wfd = self.corpus_full.get("top_50_words")[:10]
        top_10_wf = [{"word": w["word"], "frequency": w["frequency"]} for w in top_10_wfd]

        self.corpus_stats = {
            "total_papers": self.corpus_full["papers_processed"],
            "total_words": self.corpus_full["corpus_stats"]["total_words"],
            "unique_words": self.corpus_full["corpus_stats"]["unique_words_global"],
            "top_10_words": top_10_wf,
            "category_distribution": self.corpus_full["category_distribution"],
        }


    def get_paper_by_id(self, paper_id):
        return self.paper_id_map.get(paper_id)


    def match_query(self, query):
        query = query.lower().strip()
        if not query:
            return None
        terms = tokenize(query)

        matched_papers = []
        for paper in self.papers_full:
            token_title = tokenize(paper["title"])
            token_abstract = tokenize(paper["abstract"])

            if not all((t in token_title) or (t in token_abstract) for t in terms):
                continue

            score = 0
            where = set()
            for t in terms:
                score += count(token_title, t) + count(token_abstract, t)
                if t in token_title:
                    where.add("title")
                if t in token_abstract:
                    where.add("abstract")

            result = {
                "arxiv_id": paper["arxiv_id"],
                "title": paper["title"],
                "match_score": score,
                "matches_in": list(where),
            }

            matched_papers.append(result)

        matched_papers.sort(key=lambda r: (-r["match_score"], r["arxiv_id"]))
        return matched_papers


STORE = Store()

class ArxivHTTPRequestHandler(BaseHTTPRequestHandler):
    def write_json_response(self, code, data):
        json_data = json.dumps(data).encode("utf-8")
        
        # write headers
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(json_data)))
        self.end_headers()

        # write body
        self.wfile.write(json_data)
        self.wfile.flush()

    # write log
    def write_log(self, status, extra=""):
        line = f"[{get_timestamp()}] {self.command} {self.path} - {status}"
        if extra:
            line += f" ({extra})"
        print(line)

    # disable default logging
    def log_message(self, format, *args):
        return  
    

    # Handle GET requests
    def do_GET(self):
        try:
            parsed_url = urlparse(self.path)
            path = parsed_url.path
            query_params = parse_qs(parsed_url.query)   # dict of lists: key=value -> {key: [value]}

            # Handle different endpoints
            # GET /papers
            if path == "/papers":
                self.write_json_response(200, STORE.papers_brief)
                self.write_log("200 OK", f"{len(STORE.papers_brief)} results")

            # GET /papers/{arxiv_id}
            elif path.startswith("/papers/"):
                match = re.match(r"^/papers/([^/]+)$", path)
                if not match:
                    self.write_json_response(404, {"error": "Invalid endpoint"})
                    self.write_log("404 Not Found")
                    return

                paper_id = unquote(match.group(1))
                paper = STORE.get_paper_by_id(paper_id)
                if not paper:
                    self.write_json_response(404, {"error": "unknown paper ID"})
                    self.write_log("404 Not Found")
                    return
                
                paper_detailed = {
                    "arxiv_id": paper["arxiv_id"],
                    "title": paper["title"],
                    "authors": paper["authors"],
                    "abstract": paper["abstract"],
                    "categories": paper["categories"],
                    "published": paper["published"],
                    "abstract_stats": {
                        "total_words": paper["abstract_stats"]["total_words"],
                        "unique_words": paper["abstract_stats"]["unique_words"],
                        "total_sentences": paper["abstract_stats"]["total_sentences"]
                    }
                }

                self.write_json_response(200, paper_detailed)
                self.write_log("200 OK", f"Paper ID: {paper_id}")

            # GET /search?q={query}
            elif path.startswith("/search"):
                query = unquote(query_params.get("q", [""])[0]) # get value of key 'q'
                if not query:
                    self.write_json_response(400, {"error": "empty query"})
                    self.write_log("400 Bad Request")
                    return
                
                searched_papers = {
                    "query": query,
                    "results": STORE.match_query(query) or [],
                }

                
                self.write_json_response(200, searched_papers)
                self.write_log("200 OK", f"{len(searched_papers['results'])} results for query '{query}'")

            # GET /stats
            elif path == "/stats":
                self.write_json_response(200, STORE.corpus_stats)
                self.write_log("200 OK")

            # Unknown endpoint
            else:
                self.write_json_response(404, {"error": "Endpoint not found"})
                self.write_log("404 Not Found")

        except Exception as e:
            self.write_json_response(500, {"error": "Internal server error"})
            self.write_log("500 Internal Server Error")
        
def main():
    # parse port from command line
    port = 8080
    if len(sys.argv) > 1:
        if not sys.argv[1].isdigit():
            print("Error: Port must be an integer.", file=sys.stderr)
            sys.exit(1)
        port = int(sys.argv[1])
        if port < 1024 or port > 65535:
            print("Error: Port must be in the range 1024-65535.", file=sys.stderr)
            sys.exit(1)

    # load papers from JSON file
    try:
        STORE.load_papers()
    except Exception as e:
        print(f"Error loading papers: {e}", file=sys.stderr)
        sys.exit(1)

    # like socket, bind, listen, accept
    server = HTTPServer(("", port), ArxivHTTPRequestHandler) 
    print(f"{get_timestamp()} Starting server on port {port}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")

if __name__ == "__main__":
    main()