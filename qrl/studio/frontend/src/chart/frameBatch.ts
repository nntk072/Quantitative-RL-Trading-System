export class ChartFrameBatch<T> {
  private bars = new Map<number, T>();
  private ticks = 0;

  add(bucket: number, bar: T): void {
    this.bars.set(bucket, bar);
    this.ticks++;
  }

  get size(): number {
    return this.bars.size;
  }

  drain(): { bars: T[]; ticks: number } {
    const result = { bars: [...this.bars.values()], ticks: this.ticks };
    this.bars.clear();
    this.ticks = 0;
    return result;
  }
}
