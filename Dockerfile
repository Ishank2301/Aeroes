FROM node:24-bookworm-slim AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build && test -s dist/index.html && test -s 'api/[operation].ts'

FROM node:24-bookworm-slim
WORKDIR /app
COPY --from=build /app/node_modules/ node_modules/
COPY --from=build /app/dist/ dist/
COPY --from=build /app/api/ api/
COPY --from=build /app/ml_pipeline/ ml_pipeline/
COPY --from=build /app/catalog.ts /app/package.json /app/server.ts /app/tsconfig.json ./
USER node
ENV NODE_ENV=production
EXPOSE 3000
HEALTHCHECK --interval=4s --timeout=5s --retries=15 CMD node -e "fetch('http://127.0.0.1:3000/api/health').then(r=>process.exit(r.ok?0:1))"
CMD ["npm","start"]
