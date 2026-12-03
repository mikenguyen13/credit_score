--[[
book-extras.lua: boxes appended to the end of every HTML page of the book.

  - "Related in other books" (growth experiment E9): pages listed in
    related-books.lua, at most three links each, plain URLs.
  - "Cite this section" (growth experiment E7): APA and BibTeX for the book,
    with the chapter title and URL. Every page except the references page.
  - "Use this book with your AI assistant" (growth experiment E3): every page,
    home page included.

The boxes are written into the page at render time (no JavaScript needed to
see them), and only for HTML output: the PDF and EPUB are left alone. Styles
and the copy button live in _includes/book-extras.html.
]]

local MCP_ENDPOINT = "https://research-methods-mcp.vercel.app/mcp?src=book-credit-score"
local MCP_SITE = "https://research-methods-mcp.vercel.app/"
-- Same install-link format as README.md in research-methods-mcp, with this
-- book's ?src= endpoint inside the config.
local CURSOR_INSTALL = "https://cursor.com/en/install-mcp?name=research-methods&config="
  .. "eyJ1cmwiOiJodHRwczovL3Jlc2VhcmNoLW1ldGhvZHMtbWNwLnZlcmNlbC5hcHAvbWNwP3NyYz1ib29rLWNyZWRpdC1zY29yZSJ9"
local VSCODE_INSTALL = "https://insiders.vscode.dev/redirect/mcp/install?name=research-methods&config="
  .. "%7B%22type%22%3A%22http%22%2C%22url%22%3A%22https%3A%2F%2Fresearch-methods-mcp.vercel.app"
  .. "%2Fmcp%3Fsrc%3Dbook-credit-score%22%7D"

-- Steps for the assistants without a one-click button, collapsed so the box
-- stays small. The commands carry this book's ?src= endpoint.
local MCP_SRC = "book-credit-score"
local function more_setup()
  return table.concat({
    '<details class="book-extras-ai-more"><summary>Set up in Claude, ChatGPT, Gemini, and others</summary>',
    '<ul>',
    '<li><strong>Claude</strong> (web, desktop, mobile): Settings → Connectors → Add custom connector; paste the address above.</li>',
    '<li><strong>ChatGPT</strong> (web, paid plans): Settings → Apps → Advanced: turn on developer mode, then create a connector with the address above and no authentication.</li>',
    '<li><strong>Gemini</strong> (gemini.google.com): Settings → Connectors → Custom; paste the address above.</li>',
    '<li><strong>Le Chat, Perplexity, Copilot Studio</strong>: add a custom MCP connector with the address above and no authentication.</li>',
    '<li><strong>Claude Code</strong>: <code>claude mcp add --transport http research-methods &quot;', MCP_ENDPOINT, '&quot;</code></li>',
    '<li><strong>Gemini CLI</strong>: <code>gemini mcp add --transport http research-methods &quot;', MCP_ENDPOINT, '&quot;</code></li>',
    '<li><strong>Codex</strong>: <code>codex mcp add research-methods --url &quot;', MCP_ENDPOINT, '&quot;</code></li>',
    '</ul>',
    '<p><a href="', MCP_SITE, '?src=', MCP_SRC, '#setup">Windsurf, Zed, and every other assistant</a></p>',
    '</details>',
  })
end

local function ai_box()
  return table.concat({
    '<div class="book-extras-box book-extras-ai" role="note" aria-label="Use this book with your AI assistant">',
    '<p class="book-extras-title">Use this book with your AI assistant</p>',
    '<p>Ask questions about this book in Claude, ChatGPT, Gemini, Copilot, Cursor, or any assistant that supports MCP, with answers that cite the section.</p>',
    '<p class="book-extras-endpoint"><code>', MCP_ENDPOINT, '</code>',
    '<button type="button" class="book-extras-copy" data-copy="', MCP_ENDPOINT,
    '" aria-label="Copy the MCP endpoint">Copy</button></p>',
    '<p class="book-extras-install">',
    '<a href="', CURSOR_INSTALL, '"><img src="https://cursor.com/deeplink/mcp-install-dark.svg" ',
    'alt="Add to Cursor" height="24" loading="lazy"></a> ',
    '<a href="', VSCODE_INSTALL, '"><img ',
    'src="https://img.shields.io/badge/VS_Code-Install_server-0098FF?logo=visualstudiocode&amp;logoColor=white" ',
    'alt="Install in VS Code" height="24" loading="lazy"></a>',
    '</p>',
    more_setup(),
    '</div>',
  })
end

-- Citation of the book, from sources.yml in research-methods-mcp
-- (key Nguyen2026Credit). The APA book title follows the server's `cite`
-- output (sentence case); no DOI or publisher yet.
local SITE_URL = "https://mikenguyen13.github.io/credit_score/"
local BOOK_TITLE = "Credit Scoring: Theory, Methods, and Practice"
local BOOK_SUBTITLE = "An Executable Handbook for Practitioners and Academics"
local BOOK_TITLE_APA = "Credit scoring: Theory, methods, and practice"
local AUTHOR_APA = "Nguyen, M."
local AUTHOR_BIB = "Nguyen, Mike"
local YEAR = "2026"
local BIB_KEY = "Nguyen2026Credit"

local function html_escape(s)
  return (s:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;"))
end

local function bib_escape(s)
  return (s:gsub("([&%%#_])", "\\%1"))
end

-- Path of the page relative to the project, with forward slashes,
-- e.g. "chapters/07-logistic-scorecard.qmd".
local function page_path()
  local input = (quarto.doc.input_file or ""):gsub("\\", "/")
  local root = ((quarto.project and quarto.project.directory) or ""):gsub("\\", "/")
  if root ~= "" and input:sub(1, #root):lower() == root:lower() then
    input = input:sub(#root + 2)
  end
  return input
end

local function page_url(path)
  if path == "index.qmd" then
    return SITE_URL
  end
  return SITE_URL .. path:gsub("%.qmd$", ".html")
end

-- Chapter title without its number: Quarto books wrap it in a
-- .chapter-title span inside the title metadata.
local function chapter_title(doc)
  local title = doc.meta.title
  if title == nil then
    return nil
  end
  local found = nil
  pandoc.walk_inline(pandoc.Span(title), {
    Span = function(s)
      if found == nil and s.classes:includes("chapter-title") then
        found = pandoc.utils.stringify(s)
      end
    end,
  })
  found = found or pandoc.utils.stringify(title)
  -- Appendix titles arrive as "Appendix A — Title".
  return (found:gsub("^Appendix %w+ — ", ""))
end

local function cite_box(path, title)
  local url = page_url(path)
  local apa, bib
  if path == "index.qmd" then
    apa = AUTHOR_APA .. " (" .. YEAR .. "). <em>" .. BOOK_TITLE_APA .. "</em>. "
      .. '<a href="' .. url .. '">' .. url .. "</a>"
    bib = table.concat({
      "@book{" .. BIB_KEY .. ",",
      "  author   = {" .. AUTHOR_BIB .. "},",
      "  title    = {" .. BOOK_TITLE .. "},",
      "  subtitle = {" .. BOOK_SUBTITLE .. "},",
      "  year     = {" .. YEAR .. "},",
      "  url      = {" .. url .. "}",
      "}",
    }, "\n")
  else
    local stem = path:match("([^/]+)%.qmd$") or path
    local key = BIB_KEY .. "-" .. (stem:match("^([%w]+)%-") or stem)
    apa = AUTHOR_APA .. " (" .. YEAR .. "). " .. html_escape(title) .. ". In <em>"
      .. BOOK_TITLE_APA .. "</em>. " .. '<a href="' .. url .. '">' .. url .. "</a>"
    bib = table.concat({
      "@inbook{" .. key .. ",",
      "  author   = {" .. AUTHOR_BIB .. "},",
      "  title    = {" .. BOOK_TITLE .. "},",
      "  subtitle = {" .. BOOK_SUBTITLE .. "},",
      "  chapter  = {" .. bib_escape(title) .. "},",
      "  year     = {" .. YEAR .. "},",
      "  url      = {" .. url .. "}",
      "}",
    }, "\n")
  end
  return table.concat({
    '<div class="book-extras-box book-extras-cite" role="note" aria-label="Cite this section">',
    '<p class="book-extras-title">Cite this section</p>',
    '<p class="book-extras-apa">', apa, '</p>',
    '<details><summary>BibTeX</summary>',
    '<pre class="book-extras-bibtex">', html_escape(bib), '</pre>',
    '<button type="button" class="book-extras-copy" aria-label="Copy the BibTeX entry">Copy</button>',
    '</details>',
    '</div>',
  })
end

local RELATED = dofile(pandoc.path.join({
  pandoc.path.directory(PANDOC_SCRIPT_FILE), "related-books.lua",
}))

local function related_box(path)
  local links = RELATED[path]
  if links == nil or #links == 0 then
    return nil
  end
  local items = {}
  for i = 1, math.min(#links, 3) do
    local l = links[i]
    table.insert(items, '<li><a href="' .. html_escape(l.url) .. '">' .. html_escape(l.title)
      .. '</a> <span class="book-extras-book">(' .. html_escape(l.book) .. ')</span></li>')
  end
  return table.concat({
    '<div class="book-extras-box book-extras-related" role="note" aria-label="Related in other books">',
    '<p class="book-extras-title">Related in other books</p>',
    '<ul>', table.concat(items), '</ul>',
    '</div>',
  })
end

function Pandoc(doc)
  if not quarto.doc.is_format("html:js") then
    return nil
  end
  local path = page_path()
  local parts = {}
  local related = related_box(path)
  if related then
    table.insert(parts, related)
  end
  if path ~= "references.qmd" then
    table.insert(parts, cite_box(path, chapter_title(doc) or BOOK_TITLE))
  end
  table.insert(parts, ai_box())
  local html = '<div class="book-extras">' .. table.concat(parts) .. '</div>'
  doc.blocks:insert(pandoc.RawBlock("html", html))
  return doc
end
