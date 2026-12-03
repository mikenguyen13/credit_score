--[[
launch.lua: "Open in Colab" and "Open in molab" badges for a chapter notebook.

Usage, with the path relative to the repository root and without extension:

  {{< launch path="book/notebooks/07-logistic-scorecard" >}}

Colab opens <path>.ipynb and molab opens <path>.py (a marimo notebook), both
from the GitHub repository. Optional arguments: repo="owner/name",
branch="main", colab="false" or molab="false" to drop one badge. Repo and
branch can also be set once in metadata:

  launch:
    repo: mikenguyen13/credit_score
    branch: main

The badges are HTML only. Every other format (PDF, EPUB, ...) gets nothing,
so the shortcode can sit in a chapter without a content-visible guard.
]]

local DEFAULT_REPO = "mikenguyen13/credit_score"
local DEFAULT_BRANCH = "main"
local COLAB_BADGE = "https://colab.research.google.com/assets/colab-badge.svg"
local MOLAB_BADGE = "https://marimo.io/molab-shield.svg"

local function str(x)
  if x == nil then
    return nil
  end
  local s = pandoc.utils.stringify(x)
  if s == "" then
    return nil
  end
  return s
end

local function html_escape(s)
  return (s:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;"))
end

local function badge(href, img, alt)
  return '<a class="launch-badge" href="' .. html_escape(href) .. '" target="_blank" rel="noopener">'
    .. '<img src="' .. img .. '" alt="' .. alt .. '" height="20" loading="lazy"></a>'
end

return {
  ["launch"] = function(args, kwargs, meta)
    if not quarto.doc.is_format("html:js") then
      return pandoc.Null()
    end
    local path = str(kwargs["path"]) or str(args[1])
    if path == nil then
      quarto.log.warning("launch shortcode: missing path=\"...\"")
      return pandoc.Null()
    end
    path = path:gsub("^/+", ""):gsub("%.ipynb$", ""):gsub("%.py$", "")

    local cfg = meta["launch"] or {}
    local repo = str(kwargs["repo"]) or str(cfg["repo"]) or DEFAULT_REPO
    local branch = str(kwargs["branch"]) or str(cfg["branch"]) or DEFAULT_BRANCH
    local base = repo .. "/blob/" .. branch .. "/" .. path

    local parts = {}
    if str(kwargs["colab"]) ~= "false" then
      table.insert(parts, badge("https://colab.research.google.com/github/" .. base .. ".ipynb",
        COLAB_BADGE, "Open In Colab"))
    end
    if str(kwargs["molab"]) ~= "false" then
      table.insert(parts, badge("https://molab.marimo.io/github/" .. base .. ".py",
        MOLAB_BADGE, "Open in molab"))
    end
    local html = '<div class="launch-badges" role="group" aria-label="Run this chapter as a notebook">'
      .. '<span class="launch-badges-label">Run this chapter as a notebook:</span> '
      .. table.concat(parts, " ") .. '</div>'
    return pandoc.RawBlock("html", html)
  end,
}
