CREATE DATABASE IF NOT EXISTS firewall_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE firewall_db;

-- 存放模型預測紀錄與 UUID（供後續與蜜罐/測試結果對應）
CREATE TABLE IF NOT EXISTS prediction_logs (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    uuid VARCHAR(64) NOT NULL,
    model_type VARCHAR(32) NOT NULL,
    raw_payload LONGTEXT NOT NULL,
    prediction VARCHAR(64) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_uuid (uuid),
    INDEX idx_model_type (model_type),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB;

-- 禁止修改既有紀錄（INSERT ONLY 保護）
DELIMITER //
CREATE TRIGGER trg_prediction_logs_no_update
BEFORE UPDATE ON prediction_logs
FOR EACH ROW
BEGIN
    SIGNAL SQLSTATE '45000'
        SET MESSAGE_TEXT = 'prediction_logs is INSERT ONLY: UPDATE is not allowed';
END//

-- 禁止刪除既有紀錄（INSERT ONLY 保護）
CREATE TRIGGER trg_prediction_logs_no_delete
BEFORE DELETE ON prediction_logs
FOR EACH ROW
BEGIN
    SIGNAL SQLSTATE '45000'
        SET MESSAGE_TEXT = 'prediction_logs is INSERT ONLY: DELETE is not allowed';
END//
DELIMITER ;

-- 範例：建立僅允許新增（INSERT）的帳號（密碼請自行替換）
-- CREATE USER IF NOT EXISTS 'ingest_only'@'%' IDENTIFIED BY 'change_this_password';
-- REVOKE UPDATE, DELETE ON firewall_db.* FROM 'ingest_only'@'%';
-- GRANT INSERT ON firewall_db.prediction_logs TO 'ingest_only'@'%';
-- FLUSH PRIVILEGES;
