# Homebrew formula for smem. It belongs in a tap repository named `homebrew-smem` (see packaging/README.md),
# so that people can run:   brew install elishmasocialtweebs/smem/smem
# It installs the PyPI package `smem-memory` into its own private environment.
class Smem < Formula
  include Language::Python::Virtualenv

  desc "Self-hosted memory layer for AI apps: facts, profiles, documents, search and an MCP server"
  homepage "https://github.com/elishmasocialtweebs/Grounded-.ai"
  url "https://files.pythonhosted.org/packages/source/s/smem-memory/smem_memory-0.1.0.tar.gz"
  sha256 "e4172bf215929bf5ad8c386ea8749776a9eca40b4f6a48e1c718ee7f743b07ae"
  license "MIT"

  depends_on "python@3.13"

  def install
    virtualenv_create(libexec, "python3.13")
    system libexec/"bin/python", "-m", "pip", "install", "--no-cache-dir", "smem-memory==#{version}"
    bin.install_symlink libexec/"bin/smem", libexec/"bin/smem-mcp"
  end

  def caveats
    <<~EOS
      Create a key:   smem create-key "my app"
      Run the server: smem serve
      Settings are environment variables beginning with SMEM_ (see the project README).
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/smem version")
  end
end
