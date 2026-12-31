# An image of a release that you have downloaded and unpacked, or built. docs/production.md has the commands.
#   docker build -t bie -f bie-0.5.0-linux/deploy/Dockerfile bie-0.5.0-linux
FROM busybox:1.37
COPY . /opt/bie
USER 65532:65532
EXPOSE 8080
# Says whether the models are loaded and requests are welcome.
HEALTHCHECK --start-period=5m --start-interval=2s --interval=30s CMD wget -q -O /dev/null http://127.0.0.1:8080/health/ready
ENTRYPOINT ["/opt/bie/bie"]
CMD ["help"]
