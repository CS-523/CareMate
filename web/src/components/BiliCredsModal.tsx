import React, { useState } from 'react';
import { CheckCircle2, KeyRound, Loader2, ShieldCheck, Trash2, X } from 'lucide-react';
import { hasBiliCredentials, verifyBilibiliCredentials } from '../services/caremateApi';
import { BilibiliSessionCredentials, CareMateSettings } from '../types/caremate';
import { HelpTooltip } from './HelpTooltip';

interface BiliCredsModalProps {
  open: boolean;
  creds: BilibiliSessionCredentials;
  settings?: CareMateSettings;
  sameOriginFastapi?: boolean;
  onChange: (next: BilibiliSessionCredentials) => void;
  onClose: () => void;
}

export const BiliCredsModal: React.FC<BiliCredsModalProps> = ({
  open,
  creds,
  settings,
  sameOriginFastapi,
  onChange,
  onClose,
}) => {
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{
    reachable: boolean;
    isLogin: boolean;
    message: string;
  } | null>(null);

  if (!open) return null;

  const handleTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await verifyBilibiliCredentials(creds, settings, sameOriginFastapi);
      setTestResult(res);
    } catch (err) {
      setTestResult({
        reachable: false,
        isLogin: false,
        message: err instanceof Error ? err.message : '测试失败',
      });
    } finally {
      setTesting(false);
    }
  };

  const handleClear = () => {
    onChange({
      accountLabel: '',
      sessdata: '',
      biliJct: '',
      dedeUserId: '',
      rawCookie: '',
    });
    setTestResult(null);
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/50 flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="bg-white border border-[#E2DDD3] rounded-xl max-w-xl w-full overflow-hidden shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-5 py-4 border-b border-[#EFECE5] bg-[#FAF9F6]">
          <div className="flex items-center gap-2">
            <KeyRound className="w-4 h-4 text-[#0F6B73]" />
            <h3 className="text-sm font-semibold text-[#1B2420]">
              B站检索与字幕凭据配置（可选）
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭弹窗"
            className="p-1 text-[#5A6760] hover:text-[#1B2420] rounded"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 max-h-[75vh] overflow-y-auto">
          <div className="p-3.5 rounded-lg bg-[#F3F0E8] border border-[#E2DDD3] text-xs text-[#3C4842] leading-relaxed space-y-1">
            <p className="font-medium text-[#1B2420] flex items-center gap-1.5">
              <ShieldCheck className="w-4 h-4 text-[#1E4D3B] shrink-0" />
              <span>仅驻留当前浏览器内存，绝不写入磁盘或明文缓存</span>
            </p>
            <p>
              CareMate 无需登录即可直接搜索 B站视频。但 B站官方的 CC/AI 字幕接口（<code className="font-mono">/x/player/v2</code>）与高频搜索在未登录态容易触发风控；填入您自己浏览器中的会话凭据即可解锁完整字幕拉取与更稳定的检索结果。
            </p>
          </div>

          <div className="space-y-3.5">
            <div>
              <div className="flex items-center gap-1.5 mb-1.5">
                <label className="text-xs font-semibold text-[#1B2420]">
                  账号备注名称（可选）
                </label>
                <HelpTooltip
                  title="账号备注名称"
                  description="仅用于在界面顶部显示当前挂载的 B站会话标识（例如「我的养鱼号」），不会发送到 B站服务器。"
                  recommended="可留空"
                />
              </div>
              <input
                type="text"
                value={creds.accountLabel}
                onChange={(e) => onChange({ ...creds, accountLabel: e.target.value })}
                placeholder="例如：我的 B站主号（仅本地界面显示）"
                className="w-full rounded-lg border border-[#D8D1C4] bg-white px-3 py-2 text-xs text-[#1B2420] focus:outline-none focus:border-[#0F6B73]"
              />
            </div>

            <div>
              <div className="flex items-center gap-1.5 mb-1.5">
                <label className="text-xs font-semibold text-[#1B2420]">SESSDATA</label>
                <HelpTooltip
                  title="B站 SESSDATA 会话凭据"
                  description="B站网页端登录后用于鉴权的核心 Cookie 字段。在浏览器打开 bilibili.com → 按 F12 打开开发者工具 → Application/存储 → Cookies 中即可复制 SESSDATA 值。"
                  recommended="需要拉取 B站 AI/CC 字幕时填写"
                  impact="填写后可大幅降低搜索 -412 风控概率，并允许拉取需要登录态的字幕轨道。"
                />
              </div>
              <input
                type="password"
                autoComplete="off"
                value={creds.sessdata}
                onChange={(e) => onChange({ ...creds, sessdata: e.target.value })}
                placeholder="粘贴浏览器中的 SESSDATA 值（密文输入）"
                className="w-full rounded-lg border border-[#D8D1C4] bg-white px-3 py-2 text-xs font-mono text-[#1B2420] focus:outline-none focus:border-[#0F6B73]"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <div className="flex items-center gap-1.5 mb-1.5">
                  <label className="text-xs font-semibold text-[#1B2420]">bili_jct</label>
                  <HelpTooltip
                    title="bili_jct（CSRF 校验值）"
                    description="与 SESSDATA 成对出现的 B站网页端会话字段，配合使用可提高视频详情与字幕接口的请求通过率。"
                    recommended="与 SESSDATA 一同复制"
                  />
                </div>
                <input
                  type="password"
                  autoComplete="off"
                  value={creds.biliJct}
                  onChange={(e) => onChange({ ...creds, biliJct: e.target.value })}
                  placeholder="可选"
                  className="w-full rounded-lg border border-[#D8D1C4] bg-white px-3 py-2 text-xs font-mono text-[#1B2420] focus:outline-none focus:border-[#0F6B73]"
                />
              </div>
              <div>
                <div className="flex items-center gap-1.5 mb-1.5">
                  <label className="text-xs font-semibold text-[#1B2420]">DedeUserID</label>
                  <HelpTooltip
                    title="DedeUserID（B站 UID）"
                    description="您的 B站数字 UID，可与 SESSDATA 一起组成完整请求头用于识别登录会话。"
                    recommended="可选，纯数字"
                  />
                </div>
                <input
                  type="text"
                  autoComplete="off"
                  value={creds.dedeUserId}
                  onChange={(e) => onChange({ ...creds, dedeUserId: e.target.value })}
                  placeholder="可选（数字 UID）"
                  className="w-full rounded-lg border border-[#D8D1C4] bg-white px-3 py-2 text-xs font-mono tabular-nums text-[#1B2420] focus:outline-none focus:border-[#0F6B73]"
                />
              </div>
            </div>

            <div>
              <div className="flex items-center gap-1.5 mb-1.5">
                <label className="text-xs font-semibold text-[#1B2420]">
                  或直接粘贴完整 Cookie 字符串（优先使用）
                </label>
                <HelpTooltip
                  title="完整 Cookie 字符串"
                  description="如果您已从浏览器网络面板复制了整条 Cookie 请求头，可直接粘贴在此，系统会自动优先使用该字符串向 api.bilibili.com 发起请求。"
                  recommended="填写此项时无需单独拆分上方字段"
                />
              </div>
              <textarea
                rows={2}
                value={creds.rawCookie}
                onChange={(e) => onChange({ ...creds, rawCookie: e.target.value })}
                placeholder="buvid3=...; SESSDATA=...; bili_jct=..."
                className="w-full rounded-lg border border-[#D8D1C4] bg-white px-3 py-2 text-xs font-mono text-[#1B2420] focus:outline-none focus:border-[#0F6B73]"
              />
            </div>
          </div>

          {testResult && (
            <div
              className={`p-3 rounded-lg border text-xs leading-relaxed ${
                testResult.isLogin
                  ? 'bg-[#EEF6F1] border-[#BFD9C9] text-[#164A32]'
                  : testResult.reachable
                    ? 'bg-[#FAF6EC] border-[#E3D5B5] text-[#6B4E16]'
                    : 'bg-[#FDF4F2] border-[#EBC4BA] text-[#9F2D19]'
              }`}
            >
              <div className="flex items-start gap-2">
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{testResult.message}</span>
              </div>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-t border-[#EFECE5] bg-[#FAF9F6]">
          <button
            type="button"
            onClick={handleClear}
            disabled={!hasBiliCredentials(creds) && !creds.accountLabel}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#9F2D19] hover:bg-[#FDF4F2] disabled:opacity-40 rounded-md transition-colors whitespace-nowrap"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>清空凭据</span>
          </button>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleTest}
              disabled={testing}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#1B2420] bg-white border border-[#D8D1C4] hover:bg-[#EFECE5] rounded-lg transition-colors whitespace-nowrap"
            >
              {testing && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              <span>测试连通与登录态</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 text-xs font-medium text-white bg-[#1E4D3B] hover:bg-[#163B2D] rounded-lg transition-colors whitespace-nowrap"
            >
              应用到当前会话
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
