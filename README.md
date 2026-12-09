# My Pie

My Pie is a terminal coding agent that works in your project directory and saves conversations locally so you can resume them later.

## Install with Homebrew

The first Homebrew release targets Apple Silicon Macs with macOS 15 (Sequoia) or newer. These commands will work once the release archive and tap are published.

```sh
brew install web-dev-sayantan/tap/my-pie
my-pie --help
```

From your project directory, select a provider and run My Pie. For OpenRouter, set `OPENROUTER_API_KEY` in your shell or a local `.env` file and run `PROVIDER=openrouter my-pie`. For Anthropic, set `ANTHROPIC_API_KEY` and run `PROVIDER=anthropic my-pie`. The bundled catalog defaults to oMLX, which requires a running local oMLX server with a configured model. See `$(brew --prefix my-pie)/share/my-pie/.env.example` for example settings.

```sh
my-pie --continue              # Resume the most recent session
my-pie --config ~/models.json   # Use your own model catalog
brew upgrade my-pie             # Install a newer release
brew uninstall my-pie           # Remove the CLI
```

Sessions live in `~/.my-pie/sessions.db` by default and are available after a CLI upgrade or reinstall.

## Run from source

Use Node.js 26 and pnpm 12.

```sh
pnpm install --frozen-lockfile
cp .env.example .env        # Edit the provider and key for your setup
pnpm start
pnpm check
```

## Publish a Homebrew release

1. Set the release version in `package.json`. On Apple Silicon, run `pnpm install --frozen-lockfile`, `pnpm check`, and `pnpm run package:homebrew`.
2. Tag the release commit as `v<version>`. Attach `dist/homebrew/my-pie-<version>.tar.gz` to that GitHub Release. The packaging script calculates the SHA-256 of that archive and writes it into `dist/homebrew/my-pie.rb`.
3. Create the public `web-dev-sayantan/homebrew-tap` repository if needed. Copy `dist/homebrew/my-pie.rb` to `Formula/my-pie.rb` in the tap and publish that change after the archive is downloadable.
4. On a clean supported Mac, run the install command above and `brew test web-dev-sayantan/tap/my-pie`. On subsequent releases, also test `brew upgrade my-pie` and `my-pie --continue` with a session from the previous release.

## License

[MIT](LICENSE)
