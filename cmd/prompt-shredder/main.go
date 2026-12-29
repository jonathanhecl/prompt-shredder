package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/jonathanhecl/prompt-shredder/internal/config"
	"github.com/jonathanhecl/prompt-shredder/internal/server"
)

func main() {
	defaultConfig := os.Getenv("PROMPT_SHREDDER_CONFIG")
	if defaultConfig == "" {
		home, _ := os.UserHomeDir()
		defaultConfig = filepath.Join(home, ".config", "prompt-shredder", "config.json")
	}
	configPath := flag.String("config", defaultConfig, "path to config JSON")
	listen := flag.String("listen", "", "override listen address, e.g. 127.0.0.1:8787")
	flag.Parse()

	cfg, err := config.Load(*configPath)
	if err != nil {
		slog.Error("failed to load config", "path", *configPath, "error", err)
		os.Exit(1)
	}
	if *listen != "" {
		cfg.Listen = *listen
	}

	srv, err := server.New(cfg, slog.Default())
	if err != nil {
		slog.Error("failed to build server", "error", err)
		os.Exit(1)
	}
	defer srv.Close()

	httpServer := &http.Server{
		Addr:              cfg.Listen,
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	go func() {
		slog.Info("prompt-shredder listening",
			"listen", cfg.Listen,
			"censor_endpoint", cfg.Censor.Endpoint,
			"censor_model", cfg.Censor.Model,
			"final_endpoint", cfg.Final.Endpoint,
			"final_model", cfg.Final.Model,
			"rewrite_enabled", cfg.Rewrite.IsEnabled(),
		)
		if err := httpServer.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			slog.Error("server error", "error", err)
			stop()
		}
	}()

	<-ctx.Done()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = httpServer.Shutdown(shutdownCtx)
}
